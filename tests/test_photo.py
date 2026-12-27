"""Tests the photo translation server without its models, in the environment of photo/requirements.txt."""
import http.client
import io
import json
import os
import sys
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

pytest.importorskip('cv2')
pytest.importorskip('huggingface_hub')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'photo'))
import server as photo_server
from glossary import explain
from layout import Block, Line, blocks, common, split_reading, stacks
from PIL import Image
from server import Handler, Jobs, check_access
from translator import ORIENTATION, PhotoTranslator, load_photo


def line(text, x, y, w=None, h=40, score=0.0):
    w = w or len(text) * h
    return Line([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], text, score)


def photo(size=(60, 40), kind='JPEG', orientation=None):
    file, exif = io.BytesIO(), Image.Exif()
    if orientation:
        exif[ORIENTATION] = orientation
    Image.new('RGB', size, 'white').save(file, kind, exif=exif)
    return file.getvalue()


class FakeTranslator:
    def __init__(self):
        self.started, self.finish = threading.Event(), threading.Event()

    def run(self, file, job):
        width = Image.open(file).width
        if width == 66:
            raise RuntimeError
        found = [Block([line('唔該', 10, 10)])]
        job.update(size=(width, 40), scale=2.0, blocks=found, state='reading', progress=0.05)
        self.started.set()
        while width == 77 and not self.finish.wait(0.01):
            job.check()
        found[0].draft, found[0].translation = False, 'Please'
        job.update(state='done', progress=1.0)


@pytest.fixture
def client(monkeypatch):
    fake = FakeTranslator()
    monkeypatch.setattr(Handler, 'jobs', Jobs(fake))
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def ask(method, path, body=None, **headers):
        connection = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=10)
        connection.request(method, path, body, {name.replace('_', '-'): value for name, value in headers.items()})
        answer = connection.getresponse()
        result = answer.status, json.loads(answer.read())
        connection.close()
        return result
    ask.fake = fake
    yield ask
    fake.finish.set()
    server.shutdown()


def send(client, body=None, kind='image/jpeg'):
    return client('POST', '/photo', photo() if body is None else body, Content_Type=kind)


def wait(client, job_id, state):
    for _ in range(500):
        status, job = client('GET', '/photo/' + job_id)
        if status != 200 or job['state'] == state:
            return job
        time.sleep(0.01)
    raise AssertionError(job)


def test_photo_is_translated(client):
    status, answer = send(client)
    assert status == 202
    job = wait(client, answer['id'], 'done')
    assert (job['width'], job['height'], job['progress'], job['error']) == (60, 40, 1.0, None)
    assert job['blocks'] == [{'text': '唔該', 'translation': 'Please', 'draft': False,
                              'boxes': [[[20.0, 20.0], [180.0, 20.0], [180.0, 100.0], [20.0, 100.0]]]}]


def test_draft_is_shown_while_working_and_photo_can_be_cancelled(client):
    job_id = send(client, photo((77, 40)))[1]['id']
    job = wait(client, job_id, 'reading')
    assert job['blocks'][0]['draft'] and job['blocks'][0]['translation'] is None
    assert client('DELETE', '/photo/' + job_id)[0] == 200
    assert client('GET', '/photo/' + job_id)[0] == 404
    # the next photo gets its turn
    wait(client, send(client)[1]['id'], 'done')


def test_failure_is_reported_and_the_server_goes_on(client):
    job = wait(client, send(client, photo((66, 40)))[1]['id'], 'failed')
    assert job['error']
    wait(client, send(client)[1]['id'], 'done')


def test_too_many_photos(client):
    send(client, photo((77, 40)))
    assert client.fake.started.wait(5)
    statuses = [send(client)[0] for _ in range(photo_server.MAX_WAITING + 1)]
    assert statuses == [202] * photo_server.MAX_WAITING + [503]


def test_old_results_are_forgotten(client, monkeypatch):
    job_id = send(client)[1]['id']
    wait(client, job_id, 'done')
    monkeypatch.setattr(photo_server, 'KEEP', -1)
    assert client('GET', '/photo/' + job_id)[0] == 404


def test_bad_requests(client):
    assert send(client, b'no photo')[0] == 400
    assert send(client, photo(kind='PNG'))[0] == 400
    assert send(client, photo(kind='PNG'), 'image/png')[0] == 202
    assert send(client, kind='text/plain')[0] == 415
    assert send(client, b'')[0] == 413
    assert client('POST', '/photo', None, Content_Type='image/jpeg', Content_Length=str(photo_server.MAX_BODY + 1))[0] == 413
    assert client('POST', '/other', b'x')[0] == 404
    assert client('GET', '/photo/abc')[0] == 404
    assert client('DELETE', '/photo/' + '0' * 32)[0] == 404


def test_too_many_pixels(client, monkeypatch):
    monkeypatch.setattr(photo_server, 'MAX_PIXELS', 100)
    assert send(client)[0] == 413


def test_access(client, monkeypatch):
    assert client('GET', '/photo/' + '0' * 32, Host='evil.example')[0] == 403
    monkeypatch.setattr(Handler, 'token', 'x' * 16)
    assert send(client)[0] == 401
    assert client('POST', '/photo', photo(), Content_Type='image/jpeg', Authorization='Bearer ' + 'x' * 16)[0] == 202
    assert client('GET', '/health') == (200, {'status': 'ok', 'token_required': True})
    assert check_access('127.0.0.1', '') is None
    assert check_access('0.0.0.0', '')
    assert check_access('0.0.0.0', 'short')
    assert check_access('0.0.0.0', 'x' * 16) is None


def test_connection_is_reused_and_closed_by_the_client(client):
    connection = http.client.HTTPConnection('127.0.0.1', int(client.__closure__[0].cell_contents.server_port), timeout=10)
    for _ in range(3):
        connection.request('GET', '/health')
        answer = connection.getresponse()
        assert answer.read() and not answer.will_close
    connection.close()


def test_menu_prices_join_their_dish_and_columns_go_right_to_left():
    found = blocks([line('$20', 600, 105, score=0.99), line('奶茶', 50, 100), line('牛河', 50, 200), line('$58', 600, 200),
                    line('右', 900, 300, 40, 200), line('左', 800, 300, 40, 200)])
    assert [block.text for block in found] == ['奶茶 $20', '牛河 $58', '右', '左']
    assert [x.finished for x in found[0].lines] == [False, True]


def test_paragraph_is_joined_and_sign_lines_are_not():
    text = ['本大廈將於十二月三十日上午九時至', '下午五時暫停食水供應，以便進行水管', '維修工程。', '管理處啟']
    found = blocks([line(t, 50, 100 + 60 * i) for i, t in enumerate(text)])
    assert [block.text for block in found] == [''.join(text[:3]), text[3]]
    assert len(blocks([line('小心地滑', 50, 100), line('閒人免進', 50, 160)])) == 2
    assert blocks([]) == []


def test_reading_is_divided_among_lines():
    drafts = ['我仲唯公司，今晚要開OT', '不如你地食先啦', '好啦，咁我留返喲畀你']
    better = ['我仲喺公司，今晚要開OT', '不如你哋食先啦', '好啦，咁我留返啲餸畀你']
    assert split_reading('\n'.join(better), drafts) == better
    assert split_reading(better[0] + better[1] + '\n' + better[2], drafts) == better
    assert split_reading('完全唔同\n嘅嘢\n嚟㗎', drafts) is None


def test_rare_characters_give_way_to_the_draft():
    assert common('\U0002e2bd漢齋炒麵', '羅漢齋炒麵') == '羅漢齋炒麵'
    assert common('搭𨋢上去', '搭立上去') == '搭𨋢上去'


def test_stacks_keep_vertical_lines_apart():
    lines = [line('小心地滑', 0, 0), line('閒人免進', 0, 50), line('陳記跌打', 0, 0, 40, 200), line('緊急出口', 0, 100)]
    assert [len(group) for group in stacks(lines)] == [2, 1, 1]


def test_photo_is_turned_upright():
    image, size = load_photo(io.BytesIO(photo((4000, 1000), orientation=6)))
    assert size == (1000, 4000)
    assert image.shape[0] > image.shape[1] and max(image.shape) <= 3000


def test_glossary_only_mentions_what_is_there():
    assert '八達通 translates to Octopus card' in explain('冇八達通') and '西多士' not in explain('冇八達通')
    assert explain('小心地滑') == ''


class ScriptedTranslator(PhotoTranslator):
    def __init__(self, *answers):
        self.answers, self.prompts, self.seen = list(answers), [], []

    def ask(self, prompt, follow):
        self.prompts.append(prompt)
        answer = self.answers.pop(0)
        for end in range(1, len(answer) + 1):
            follow(answer[:end])
            self.seen.append([block.translation for block in self.group])
        return answer

    def go(self, *texts):
        self.group = [Block([line(text, 0, 60 * i)]) for i, text in enumerate(texts)]
        self.job = photo_server.Job(None)
        self.translate(self.group, self.job, 0, len(texts))
        return [block.translation for block in self.group]


def test_translations_appear_line_by_line_and_prices_are_copied():
    fake = ScriptedTranslator('Beef ho fun\nMilk tea')
    assert fake.go('牛河 $58', '奶茶 $20') == ['Beef ho fun $58', 'Milk tea $20']
    assert ['Beef ho fun $58', None] in fake.seen
    assert '$' not in fake.prompts[0].split('\n\n')[-1]
    assert fake.job.progress == 1.0


def test_blocks_are_translated_one_by_one_when_the_lines_do_not_match():
    fake = ScriptedTranslator('Beef ho fun and milk tea', 'Beef ho fun', 'Milk\ntea')
    assert fake.go('牛河', '奶茶') == ['Beef ho fun', 'Milk tea']


def test_split_price():
    def split(*texts):
        return Block([line(text, 0, 0) for text in texts]).split_price()
    assert split('牛河  $58') == ('牛河', '$58')
    assert split('牛河', '$58.50') == ('牛河', '$58.50')
    assert split('牛河', '大 $58', '$60') == ('牛河大 $58', '$60')
    assert split('電話 2345 6789') == ('電話 2345 6789', '')
    assert split('每盒加$2起') == ('每盒加$2起', '')
