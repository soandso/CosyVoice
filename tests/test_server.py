import json
import os
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from yue_server import Handler


class FakeTTS:
    sample_rate = 24000

    def speak(self, text, speed, seed):
        if text == 'boom':
            raise RuntimeError
        return np.zeros(2400, dtype=np.float32)


@pytest.fixture
def url(monkeypatch):
    monkeypatch.setattr(Handler, 'tts', FakeTTS())
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield 'http://127.0.0.1:{}/tts'.format(server.server_port)
    server.shutdown()


def post(url, body, content_type='application/json'):
    request = urllib.request.Request(url, body.encode(), {'Content-Type': content_type})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_returns_wav(url):
    status, body = post(url, json.dumps({'text': '你好'}))
    assert status == 200 and body[:4] == b'RIFF'


@pytest.mark.parametrize('body', ['', 'x', '[]', '{}', '{"text": ""}', '{"text": 1}', '{"text": "a", "speed": 9}', '{"text": "a", "speed": null}'])
def test_rejects_bad_body(url, body):
    assert post(url, body)[0] in (400, 413)


def test_rejects_web_form(url):
    assert post(url, '{"text": "a"}', 'text/plain')[0] == 415


def test_reports_failure(url):
    assert post(url, '{"text": "boom"}')[0] == 500
