import gzip
import hashlib
import http.client
import io
import json
import os
import socket
import sys
import threading
import types
import urllib.error
import urllib.request
import zipfile
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import yue_server
from yue_server import Handler, check_access


class FakeTTS:
    sample_rate = 24000
    progress = types.SimpleNamespace(value=lambda: 0.42)

    def __init__(self):
        self.started, self.finish = threading.Event(), threading.Event()

    def speak(self, text, speed, seed):
        if text == 'slow':
            self.started.set()
            assert self.finish.wait(10)
        if text == 'boom':
            raise RuntimeError
        return np.zeros(2400, dtype=np.float32)

    def speak_parts(self, text, speed, seed):
        yield self.speak(text, speed, seed) + 0.5
        if text == 'break':
            raise RuntimeError
        self.started.set()
        assert text != 'wait' or self.finish.wait(10)
        yield np.full(1200, -2, dtype=np.float32)


@pytest.fixture
def url(monkeypatch):
    monkeypatch.setattr(Handler, 'tts', FakeTTS())
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield 'http://127.0.0.1:{}/tts'.format(server.server_port)
    server.shutdown()


def post(url, body, content_type='application/json', **headers):
    request = urllib.request.Request(url, body.encode(), {'Content-Type': content_type, **headers})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_returns_wav(url):
    status, body = post(url, json.dumps({'text': '你好'}))
    assert status == 200 and body[:4] == b'RIFF'


def test_streams_while_speaking(url):
    host = url.split('/')[2]
    connection = http.client.HTTPConnection(host, timeout=10)
    ask = lambda text: connection.request('POST', '/tts', json.dumps({'text': text, 'stream': True}), {'Content-Type': 'application/json'}) or connection.getresponse()
    response = ask('wait')
    assert response.status == 200 and response.getheader('Content-Type') == 'audio/pcm;rate=24000;channels=1'
    # the first part is here before the second is made
    assert (np.frombuffer(response.read(4800), '<i2') == 16383).all()
    Handler.tts.finish.set()
    assert (np.frombuffer(response.read(), '<i2') == -32767).all()
    # the connection still works, and a failure before any speech is reported as usual
    assert ask('boom').read() == b'synthesis failed, see the server log'
    assert len(ask('你好').read()) == 7200
    # a failure after the start must not look like the end
    with pytest.raises(http.client.IncompleteRead):
        ask('break').read()
    assert post(url, json.dumps({'text': '你好', 'stream': 'yes'}))[0] == 400


def test_stream_stops_when_client_leaves(url, monkeypatch):
    closed = threading.Event()

    def speak_parts(*args):
        try:
            while True:
                yield np.zeros(2400, dtype=np.float32)
                closed.wait(0.01)
        finally:
            closed.set()
    monkeypatch.setattr(Handler.tts, 'speak_parts', speak_parts)
    connection = http.client.HTTPConnection(url.split('/')[2], timeout=10)
    connection.request('POST', '/tts', json.dumps({'text': '你好', 'stream': True}), {'Content-Type': 'application/json'})
    response = connection.getresponse()
    response.read(10)
    response.close()
    connection.close()
    assert closed.wait(5)


def test_silence_trimmed_from_parts():
    import yue_tts
    tone = np.sin(np.arange(24000) / 10).astype(np.float32)
    quiet = np.zeros(24000, dtype=np.float32)
    speech = np.concatenate([quiet, tone, quiet, tone, quiet])
    trimmer = yue_tts.SilenceTrimmer(24000)
    parts = [trimmer.add(speech[i: i + 30000], i == 90000) for i in range(0, 120000, 30000)]
    assert np.array_equal(np.concatenate(parts), yue_tts.trim_silence(speech, 24000))


def test_listener_asks_just_in_time(monkeypatch):
    import yue_tts
    now = [100.0]
    monkeypatch.setattr(yue_tts.time, 'time', lambda: now[0])
    listener = yue_tts.Listener()
    assert listener.due()
    now[0] += 1  # it took a second to make this part of 5 seconds
    listener.hears(5)
    assert not listener.due()
    now[0] += 3.4
    assert listener.due()


@pytest.mark.parametrize('first_scores, whole_scores, parts, tries', [
    ([0.95], [], 2, 1),  # the start sounds Cantonese, so it plays while the rest is made
    ([0.5], [0.95], 1, 1),  # unsure about the start, but all of it is good
    ([0.1, 0.95], [0.1], 2, 2),  # nothing of the bad try is heard
])
def test_plays_early_once_cantonese(first_scores, whole_scores, parts, tries):
    import yue_tts
    from cosyvoice.cli.model import WHOLE
    tone, started = np.sin(np.arange(36000) / 10).astype(np.float32), []

    def speech_parts(text, voice, speed, listener):
        started.append(text)
        if (yield tone, False) == WHOLE:
            yield None
            yield np.concatenate([tone, tone]), True
        else:
            yield tone, True
    scores = {36000: list(first_scores), 72000: list(whole_scores)}
    tts = types.SimpleNamespace(args=types.SimpleNamespace(instruct='用粤语说这句话', prompt_wav='x.wav', tries=5), voices=['a', 'b'], sample_rate=24000, best_tries={},
                                words={}, progress=types.SimpleNamespace(start_piece=lambda: None), speech_parts=speech_parts,
                                check=types.SimpleNamespace(score=lambda speech, rate: scores[36000 if len(speech) < 40000 else 72000].pop(0)))
    tts.remember, tts.is_noise = lambda *args: yue_tts.YueTTS.remember(tts, *args), lambda *args: yue_tts.YueTTS.is_noise(tts, *args)
    heard = list(yue_tts.YueTTS.speak_piece(tts, '你好嗎', 1.0, 0, yue_tts.Listener()))
    assert len(heard) == parts and abs(sum(map(len, heard)) - 72000) < 200
    assert len(started) == tries and not any(scores.values())
    # the same text again plays its best try early, without a check
    assert len(list(yue_tts.YueTTS.speak_piece(tts, '你好嗎', 1.0, 0, yue_tts.Listener()))) == 2


@pytest.mark.parametrize('again_is_noise', [False, True])
def test_noise_is_not_played(again_is_noise):
    import yue_tts
    tone = (np.sin(np.arange(36000) / 10) / 10).astype(np.float32)
    noise = np.random.default_rng(0).uniform(-0.8, 0.8, 72000).astype(np.float32)
    stopped = []

    def speech_parts(text, voice, speed, listener):
        try:
            yield tone, False
            yield tone, False
            yield noise, False
            raise AssertionError('goes on after noise')
        finally:
            stopped.append(True)

    def speak_whole(text, voice, speed):
        assert stopped
        return np.concatenate([tone, tone, noise if again_is_noise else tone])
    tts = types.SimpleNamespace(args=types.SimpleNamespace(instruct='用粤语说这句话', prompt_wav='x.wav', tries=5), voices=['a'], sample_rate=24000, best_tries={},
                                words={}, speech_parts=speech_parts, speak_whole=speak_whole, remember=lambda *args: None,
                                check=types.SimpleNamespace(score=lambda speech, rate: 0.95 if abs(speech).max() < 0.2 else 0.1))
    tts.is_noise = lambda *args: yue_tts.YueTTS.is_noise(tts, *args)
    speech = np.concatenate(list(yue_tts.YueTTS.speak_piece(tts, '你好嗎', 1.0, 0, yue_tts.Listener())))
    # the good speech is heard once, without a gap or a repeat
    assert abs(len(speech) - 36000 * (2 if again_is_noise else 3)) < 200
    assert abs(speech - np.concatenate([tone] * 3)[:len(speech)]).max() < 1e-6 and abs(speech).max() < 0.2


def test_returns_mp3(url):
    status, body = post(url, json.dumps({'text': '你好', 'format': 'mp3'}))
    assert status == 200 and (body[:3] == b'ID3' or body[0] == 0xff)
    assert post(url, json.dumps({'text': '你好', 'format': 'exe'}))[0] == 400
    assert post(url, json.dumps({'text': '你好', 'format': []}))[0] == 400


@pytest.mark.parametrize('body', ['', 'x', '[]', '{}', '{"text": ""}', '{"text": 1}', '{"text": "a", "speed": 9}', '{"text": "a", "speed": null}', '{"text": "a", "seed": -1}',
                                  '{"text": "a", "seed": 4294967296}', '{"text": "a", "seed": 1e999}', '[' * 60000,
                                  '{"text": "a", "id": 1}', '{"text": "a", "id": "a/b"}'])
def test_rejects_bad_body(url, body):
    assert post(url, body)[0] in (400, 413)


def test_rejects_web_form(url):
    assert post(url, '{"text": "a"}', 'text/plain')[0] == 415


def test_reports_failure(url):
    assert post(url, '{"text": "boom"}')[0] == 500


def test_token(url, monkeypatch):
    monkeypatch.setattr(Handler, 'token', 'a' * 32)
    body = '{"text": "a"}'
    assert post(url, body)[0] == 401
    assert post(url, body, Authorization='Bearer wrong')[0] == 401
    assert post(url, body, Authorization='Bearer ' + 'a' * 32)[0] == 200


def test_network_needs_token():
    assert check_access('127.0.0.1', '') is None
    assert check_access('0.0.0.0', '')
    assert check_access('0.0.0.0', 'short')
    assert check_access('::', 'a' * 32)
    assert check_access('0.0.0.0', 'a' * 32) is None


def get(url, **headers):
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(urllib.request.Request(url, headers=headers)) as response:
        return response.headers, response.read()


def test_page_and_health(url, monkeypatch):
    monkeypatch.setattr(yue_server, 'APK', '')
    base = url[:-len('tts')]
    headers, body = get(base)
    assert headers.get_content_type() == 'text/html' and "default-src 'none'" in headers['Content-Security-Policy'] and b'<textarea' in body
    assert json.loads(get(base + 'health')[1]) == {'status': 'ok', 'token_required': False, 'android_app': False, 'android_app_sha256': None}
    assert get(base + '?')[1] == body
    headers, packed = get(base, **{'Accept-Encoding': 'gzip, deflate'})
    assert headers['Content-Encoding'] == 'gzip' and gzip.decompress(packed) == body and len(packed) < len(body) / 2
    monkeypatch.setattr(Handler, 'token', 'a' * 32)
    assert json.loads(get(base + 'health')[1])['token_required'] is True


def test_rejects_foreign_host_without_token(url, monkeypatch):
    body = '{"text": "a"}'
    assert post(url, body, Host='evil.example')[0] == 403
    assert post(url, body, Host='127.evil.example:80')[0] == 403
    assert post(url, body, Host='localhost:50050')[0] == 200
    monkeypatch.setattr(Handler, 'token', 'a' * 32)
    assert post(url, body, Host='tts.lan', Authorization='Bearer ' + 'a' * 32)[0] == 200


def test_progress(url, monkeypatch):
    progress, auth = url[:-len('tts')] + 'progress/', {'Authorization': 'Bearer ' + 'a' * 32}
    monkeypatch.setattr(Handler, 'token', 'a' * 32)
    worker = threading.Thread(target=post, args=(url, '{"text": "slow", "id": "one"}'), kwargs=auth)
    worker.start()
    try:
        assert Handler.tts.started.wait(10)
        assert json.loads(get(progress + 'one', **auth)[1]) == {'state': 'working', 'progress': 0.42}
        assert json.loads(get(progress + 'two', **auth)[1])['state'] == 'waiting'
        with pytest.raises(urllib.error.HTTPError) as error:
            get(progress + 'one')
        assert error.value.code == 401
    finally:
        Handler.tts.finish.set()
        worker.join()
    assert json.loads(get(progress + 'one', **auth)[1])['state'] == 'waiting'


def test_progress_estimate():
    from yue_tts import Progress
    hooks = []
    estimator = types.SimpleNamespace(register_forward_pre_hook=hooks.append)
    model = types.SimpleNamespace(tts_speech_token_dict={}, flow=types.SimpleNamespace(n_timesteps=10, decoder=types.SimpleNamespace(estimator=estimator)))
    progress = Progress(model)
    seen = [progress.value()]
    progress.start(['一二三', '四五六'])
    for _ in range(2):
        model.tts_speech_token_dict = {'a': []}
        for _ in range(30):
            model.tts_speech_token_dict['a'].append(1)
            seen.append(progress.value())
        progress.start_piece()  # the sentence is spoken again
        seen.append(progress.value())
        for _ in range(10):
            hooks[0](None, None)
            seen.append(progress.value())
        model.tts_speech_token_dict = {}
        progress.finish_piece()
        seen.append(progress.value())
    assert seen[0] == 0 and seen == sorted(seen) and seen[-1] == 1 and max(seen[:-1]) < 1


def test_extension_download(url, monkeypatch):
    monkeypatch.setattr(Handler, 'token', 'secret' * 5)
    headers, body = get(url[:-len('tts')] + 'speak-cantonese.zip', Host='tts.lan:50050')
    packed = zipfile.ZipFile(io.BytesIO(body))
    assert headers.get_content_type() == 'application/zip' and 'speak-cantonese/manifest.json' in packed.namelist()
    assert json.loads(packed.read('speak-cantonese/server.json')) == {'server': 'http://tts.lan:50050'}
    assert not any(b'secret' * 5 in packed.read(name) for name in packed.namelist())
    with pytest.raises(urllib.error.HTTPError):
        get(url[:-len('tts')] + 'speak-cantonese.zip', Host='a"b')


def test_connection_is_reused(url, monkeypatch):
    monkeypatch.setattr(Handler, 'token', 'a' * 32)
    client = http.client.HTTPConnection(url.split('/')[2], timeout=10)
    client.connect()
    first, body, headers = client.sock, '{"text": "a"}', {'Content-Type': 'application/json'}
    for path, extra, expected in [('/tts', {}, 401), ('/tts', {'Authorization': 'Bearer ' + 'a' * 32}, 200), ('/other', {}, 404)]:
        client.request('POST', path, body, {**headers, **extra})
        response = client.getresponse()
        response.read()
        assert response.status == expected and client.sock is first
    client.close()


@pytest.mark.parametrize('request_line', ['GET / HTTP/1.0', 'GET / HTTP/1.1'])
def test_client_hangs_up_first(url, monkeypatch, request_line):
    monkeypatch.setattr(yue_server, 'IDLE_TIMEOUT', 1.5)
    host = url.split('/')[2]
    with socket.create_connection(host.split(':'), timeout=0.5) as client:
        client.sendall('{}\r\nHost: {}\r\nConnection: close\r\n\r\n'.format(request_line, host).encode())
        received = b''
        with pytest.raises(socket.timeout):
            while True:
                data = client.recv(65536)
                assert data, 'the server closed first'
                received += data
        assert received.endswith(b'</html>\n')
        # a client that never hangs up is dropped in the end
        client.settimeout(5)
        assert client.recv(1) == b''


def test_android_app_download(url, monkeypatch, tmp_path):
    base, apk = url[:-len('tts')], tmp_path / 'app.apk'
    monkeypatch.setattr(yue_server, 'APK', str(apk))
    with pytest.raises(urllib.error.HTTPError) as error:
        get(base + 'speak-cantonese.apk')
    assert error.value.code == 404
    apk.write_bytes(b'PK' + bytes(1000))
    headers, body = get(base + 'speak-cantonese.apk')
    assert headers.get_content_type() == 'application/vnd.android.package-archive' and body == apk.read_bytes()
    health = json.loads(get(base + 'health')[1])
    assert health['android_app'] is True and health['android_app_sha256'] == hashlib.sha256(body).hexdigest()


def test_skips_client_that_left(url, monkeypatch):
    spoken, speak = [], Handler.tts.speak
    monkeypatch.setattr(Handler.tts, 'speak', lambda text, *args: (spoken.append(text), speak(text, *args))[1])
    worker = threading.Thread(target=post, args=(url, '{"text": "slow"}'))
    worker.start()
    assert Handler.tts.started.wait(10)
    body = b'{"text": "gone"}'
    with socket.create_connection(url.split('/')[2].split(':')) as client:
        client.sendall(b'POST /tts HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n' % len(body) + body)
    Handler.tts.finish.set()
    worker.join()
    assert post(url, '{"text": "last"}')[0] == 200
    assert spoken == ['slow', 'last']


@pytest.mark.parametrize('instruct, used', [('用粤语说这句话', True), ('用四川话说这句话', False)])
def test_cantonese_lead_in(instruct, used):
    import yue_tts
    stored = {}

    def add(prompt, wav, name):
        stored[name] = prompt
        cosyvoice.frontend.spk2info[name] = {}
    cosyvoice = types.SimpleNamespace(add_zero_shot_spk=add, frontend=types.SimpleNamespace(spk2info={}))
    tts = types.SimpleNamespace(args=types.SimpleNamespace(instruct=instruct, prompt_wav='x.wav'), cosyvoice=cosyvoice, device='cpu')
    yue_tts.YueTTS.add_voice(tts)
    assert tts.voices == list(stored) and len(stored) == (2 if used else 1)
    for name, prompt in stored.items():
        voice = cosyvoice.frontend.spk2info[name]
        tokens = voice['llm_prompt_speech_token']
        # the instruction ends before the example starts, and the example's text and speech come together
        assert prompt.startswith(instruct + yue_tts.END_OF_PROMPT)
        assert prompt.endswith(yue_tts.END_OF_PROMPT) is not used
        assert tokens.shape == (1, int(voice['llm_prompt_speech_token_len'])) and (tokens.shape[1] > 50) is used
        assert ((tokens >= 0) & (tokens < 6561)).all()


@pytest.mark.parametrize('text, instruct, scores, tries, kept', [
    ('這個多少錢？', '用粤语说这句话', [0.1, 0.95, 0.99], 5, 2),  # stops at the first good one
    ('這個多少錢？', '用粤语说这句话', [0.1, 0.8, 0.2, 0.3, 0.4], 5, 2),  # keeps the best when none is good
    ('真心好吃！', '用粤语说这句话', [0.1, 0.2, 0.3], 3, 3),
    ('你好', '用粤语说这句话', [0.1, 0.8, 0.2], 5, 2),  # the check is unsure about short clips, so it stops sooner
    ('hello', '用粤语说这句话', [0.0], 5, 1),  # nothing to check
    ('這個多少錢？', '用四川话说这句话', None, 5, 1),
])
def test_speaks_again_until_cantonese(text, instruct, scores, tries, kept):
    import numpy as np
    import torch
    import yue_tts
    calls = []

    def inference(text, _, wav, zero_shot_spk_id, speed, text_frontend):
        calls.append((text, zero_shot_spk_id))
        yield {'tts_speech': torch.full((1, 12000 if text == '你好' else 36000), len(calls) / 10)}
    check = scores and types.SimpleNamespace(score=lambda speech, rate: scores[len(calls) - 1])
    tts = types.SimpleNamespace(args=types.SimpleNamespace(instruct=instruct, prompt_wav='x.wav', tries=tries), check=check, voices=['a', 'b'], sample_rate=24000,
                                cosyvoice=types.SimpleNamespace(inference_zero_shot=inference), progress=types.SimpleNamespace(start_piece=lambda: None), best_tries={}, words={})
    tts.remember = lambda *args: yue_tts.YueTTS.remember(tts, *args)
    tts.speak_whole = lambda *args: yue_tts.YueTTS.speak_whole(tts, *args)
    speech, = yue_tts.YueTTS.speak_piece(tts, text, 1.0, 0)
    assert np.allclose(speech, kept / 10)
    # the wording is only respelled for the cantonese model, and tries differ in spelling and example
    assert calls[0][0] == (text.replace('這', '者') if check else text)
    assert len(set(calls)) == min(len(calls), 4 if '這' in text else 2)
    assert len(calls) == (len(scores) if scores else 1) or kept == len(calls)
    if check:
        # the same text again goes straight to the best try
        winner, count = calls[kept - 1], len(calls)
        list(yue_tts.YueTTS.speak_piece(tts, text, 1.0, 0))
        assert calls[count:] == [winner]


def test_same_sounding_words():
    import yue_tts
    words = yue_tts.load_words()
    assert all(len(word) == len(same_sound) and word != same_sound for word, same_sound in words.items())
    # a listed word is never given to the model as written, other text is left alone
    assert yue_tts.spellings('招牌燒賣', words) == ['椒牌消賣']
    assert yue_tts.spellings('這是招牌', words) == ['者是椒牌', '這是椒牌']
    assert yue_tts.spellings('真心好吃！', words) == ['真心好吃！']
