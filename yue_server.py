"""Keeps CosyVoice2-Yue loaded and answers speech requests, from this computer only by default.

python yue_server.py --prompt-wav my_voice.wav
curl -H 'Content-Type: application/json' -d '{"text": "你好"}' http://127.0.0.1:50050/tts -o out.wav

Open http://127.0.0.1:50050 in a browser for a page to type into.
Add "id": "abc" to the request to follow it at /progress/abc.
Add "stream": true to get the speech while it is being made, as raw samples: 16 bit little endian, 24 kHz, mono.
To accept other computers, set YUE_TTS_TOKEN and pass --host. Clients then send "Authorization: Bearer <token>".
"""
import argparse
import contextlib
import gzip
import hashlib
import hmac
import io
import ipaddress
import json
import logging
import os
import queue
import re
import select
import socket
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from yue_tts import YueTTS, add_model_args

MAX_BODY = 64 * 1024
MIN_TOKEN = 16
IDLE_TIMEOUT = 120  # seconds an answered client may take to ask again or hang up
SEND_TIMEOUT = 300  # seconds for sending one clip, connections can be slow
FORMATS = {'wav': 'audio/wav', 'mp3': 'audio/mpeg'}
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'yue_page.html')
# the Android app is offered on the page when this file exists
APK = os.environ.get('YUE_TTS_APK') or os.path.expanduser('~/.local/share/yue-tts/speak-cantonese.apk')
EXTENSION = os.path.join(os.path.dirname(PAGE), 'extension')
PAGE_POLICY = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; media-src blob:; "
               "form-action 'self'; frame-ancestors 'none'; base-uri 'none'")


def pack_extension(address):
    """Return the Chrome extension as a zip, set up for the server at this address."""
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, 'w', zipfile.ZIP_DEFLATED) as f:
        for name in sorted(os.listdir(EXTENSION)):
            if name != 'server.json':
                f.write(os.path.join(EXTENSION, name), 'speak-cantonese/' + name)
        f.writestr('speak-cantonese/server.json', json.dumps({'server': address}))
    return packed.getvalue()


class Handler(BaseHTTPRequestHandler):
    tts, token, lock = None, '', threading.Lock()
    current = None  # id of the request being spoken
    timeout = 30  # seconds a client may stall while sending its request
    protocol_version = 'HTTP/1.1'
    disable_nagle_algorithm = True

    def handle(self):
        super().handle()
        # NOTE let the client hang up first. A relay in between, such as a Tailscale subnet router, can lose
        # the end of an answer when the server closes right after sending it
        try:
            left = 16 * MAX_BODY
            while left > 0:
                data = self.rfile.read1(MAX_BODY)
                if not data:
                    break
                left -= len(data)
        except OSError:
            pass

    def reply(self, status, body, content_type='text/plain; charset=utf-8'):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        if content_type.startswith('text/html'):
            self.send_header('Vary', 'Accept-Encoding')
            if 'gzip' in self.headers.get('Accept-Encoding', ''):
                body = gzip.compress(body)
                self.send_header('Content-Encoding', 'gzip')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('X-Content-Type-Options', 'nosniff')
        if content_type.startswith('text/html'):
            self.send_header('Content-Security-Policy', PAGE_POLICY)
            self.send_header('Cache-Control', 'no-cache')
        self.end_headers()
        self.connection.settimeout(SEND_TIMEOUT)
        self.wfile.write(body)
        # a relay takes a large answer at once and passes it on slowly, so allow for 20 KB a second
        self.connection.settimeout(IDLE_TIMEOUT + len(body) / 20000)

    def authorized(self):
        sent = self.headers.get('Authorization', '')
        return not self.token or hmac.compare_digest(sent.encode('utf-8', 'replace'), 'Bearer {}'.format(self.token).encode())

    def local_name(self):
        # NOTE without a token, only answer to a local name, so a site cannot reach the server by pointing its own domain at 127.0.0.1
        host = self.headers.get('Host', '').rsplit(':', 1)[0]
        return host == 'localhost' or (host.startswith('127.') and host.replace('.', '').isdigit())

    def refused(self):
        if not self.authorized():
            self.reply(401, b'missing or wrong token')
        elif not self.token and not self.local_name():
            self.reply(403, b'use 127.0.0.1 or localhost')
        else:
            return False
        return True

    def reply_early(self, parts):
        """Send speech while it is being made. Returns False when there was none, then nothing was sent."""
        ready, failed, writer = queue.Queue(), threading.Event(), None

        def write():
            # NOTE in a thread, so a slow connection does not hold up the speech or the next request
            sent = 0
            try:
                self.connection.settimeout(SEND_TIMEOUT)
                while True:
                    data = ready.get()
                    if data is None:
                        # without this end mark the client knows that the speech is not complete
                        self.wfile.write(b'' if failed.is_set() else b'0\r\n\r\n')
                        break
                    self.wfile.write(b'%x\r\n%s\r\n' % (len(data), data))
                    sent += len(data)
                self.connection.settimeout(IDLE_TIMEOUT + sent / 20000)
            except OSError:
                failed.set()
        try:
            for part in parts:
                if writer is None:
                    self.send_response(200)
                    self.send_header('Content-Type', 'audio/pcm;rate={};channels=1'.format(self.tts.sample_rate))
                    self.send_header('Transfer-Encoding', 'chunked')
                    self.send_header('X-Content-Type-Options', 'nosniff')
                    self.end_headers()
                    writer = threading.Thread(target=write)
                    writer.start()
                ready.put((part.clip(-1, 1) * 32767).astype('<i2').tobytes())
                if failed.is_set() or self.client_left():
                    failed.set()
                    break
        except Exception:
            if writer is None:
                raise
            logging.exception('synthesis failed')
            failed.set()
        self.finish_early = writer, ready, failed
        return writer is not None

    def end_early(self):
        """Wait until the client has all of the speech."""
        writer, ready, failed = self.finish_early
        ready.put(None)
        writer.join()
        if failed.is_set():
            self.close_connection = True
            with contextlib.suppress(OSError):
                self.connection.shutdown(socket.SHUT_WR)

    def log_request(self, code='-', size='-'):
        # clients ask for progress about once a second, keep that out of the log
        if not self.path.startswith('/progress/'):
            super().log_request(code, size)

    def client_left(self):
        # a client that hung up while it waited for its turn needs no speech
        try:
            return bool(select.select([self.connection], [], [], 0)[0]) and not self.connection.recv(1, socket.MSG_PEEK)
        except OSError:
            return True

    def do_GET(self):
        # a form sent before the page's script has loaded asks for /?
        if self.path.split('?')[0] == '/':
            with open(PAGE, 'rb') as f:
                return self.reply(200, f.read(), 'text/html; charset=utf-8')
        if self.path == '/speak-cantonese.zip':
            host = self.headers.get('Host', '')
            if not re.fullmatch(r'[0-9A-Za-z.-]+(:[0-9]+)?', host):
                return self.reply(400, b'unexpected address')
            return self.reply(200, pack_extension('http://' + host), 'application/zip')
        if self.path == '/speak-cantonese.apk' and os.path.isfile(APK):
            with open(APK, 'rb') as f:
                return self.reply(200, f.read(), 'application/vnd.android.package-archive')
        if self.path == '/health':
            health = {'status': 'ok', 'token_required': bool(self.token), 'android_app': os.path.isfile(APK), 'android_app_sha256': app_sha256()}
            return self.reply(200, json.dumps(health).encode(), 'application/json')
        if self.path.startswith('/progress/'):
            if self.refused():
                return None
            working = self.path[len('/progress/'):] == Handler.current
            body = {'state': 'working', 'progress': round(self.tts.progress.value(), 3)} if working else {'state': 'waiting', 'progress': 0}
            return self.reply(200, json.dumps(body).encode(), 'application/json')
        self.reply(404, b'not found')

    def do_POST(self):
        import soundfile
        # NOTE read the body before any answer, or the rest of it would be taken for the next request
        length = self.headers.get('Content-Length', '')
        if not length.isdecimal() or not 0 < int(length) <= MAX_BODY:
            self.close_connection = True
            return self.reply(413, b'body is empty or too large')
        body = self.rfile.read(int(length))
        if self.path != '/tts':
            return self.reply(404, b'not found')
        if self.refused():
            return None
        # NOTE a web page cannot send this type to another origin without asking first, so sites you visit cannot use the server
        if self.headers.get_content_type() != 'application/json':
            return self.reply(415, b'send application/json')
        try:
            request = json.loads(body)
            text, speed, seed = request['text'], float(request.get('speed', 1.0)), int(request.get('seed', 0))
            request_id, audio_format = request.get('id'), request.get('format', 'wav')
            if not isinstance(text, str) or not text.strip() or not 0.5 <= speed <= 2.0 or not 0 <= seed < 2 ** 32:
                raise ValueError
            if audio_format not in FORMATS:
                raise ValueError
            stream = request.get('stream', False)
            if not isinstance(stream, bool):
                raise ValueError
            if request_id is not None and not re.fullmatch('[0-9A-Za-z-]{1,64}', request_id):
                raise ValueError
        except (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError):
            return self.reply(400, b'expected {"text": "...", "speed": 0.5 to 2.0, "seed": 0 to 4294967295, "format": "wav" or "mp3", "stream": true or false}')
        try:
            # one sentence at a time, the card has memory for one
            with self.lock:
                if self.client_left():
                    self.close_connection = True
                    return None
                Handler.current = request_id
                try:
                    if stream:
                        with contextlib.closing(self.tts.speak_parts(text, speed, seed)) as parts:
                            speech = [0] if self.reply_early(parts) else []
                    else:
                        speech = self.tts.speak(text, speed, seed)
                finally:
                    Handler.current = None
        except Exception:
            logging.exception('synthesis failed')
            return self.reply(500, b'synthesis failed, see the server log')
        if len(speech) == 0:
            return self.reply(400, b'nothing to say')
        if stream:
            return self.end_early()
        clip = io.BytesIO()
        soundfile.write(clip, speech, self.tts.sample_rate, format=audio_format.upper())
        self.reply(200, clip.getvalue(), FORMATS[audio_format])


def app_sha256():
    """Return the checksum of the Android app on offer, or None. The app compares it with its own to find updates."""
    try:
        with open(APK, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def check_access(host, token):
    """Return why this host and token must not be served, or None."""
    if token and len(token) < MIN_TOKEN:
        return 'YUE_TTS_TOKEN must have at least {} characters'.format(MIN_TOKEN)
    try:
        address = ipaddress.IPv4Address(host)
    except ValueError:
        return '--host must be an IPv4 address, e.g. 0.0.0.0'
    if not address.is_loopback and not token:
        return 'set YUE_TTS_TOKEN before listening on {}'.format(host)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--host', default='127.0.0.1', help='address to listen on, other than 127.0.0.1 needs YUE_TTS_TOKEN')
    parser.add_argument('--port', type=int, default=50050)
    add_model_args(parser)
    args = parser.parse_args()
    token = os.environ.get('YUE_TTS_TOKEN', '').strip()
    problem = check_access(args.host, token)
    if problem:
        sys.exit(problem)
    Handler.token = token
    Handler.tts = YueTTS(args)
    Handler.tts.warm_up()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print('ready on http://{}:{}'.format(args.host, args.port), flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
