"""Reads Chinese text in photos and translates it to English, for this computer only by default.

python photo/server.py
curl -H 'Content-Type: image/jpeg' --data-binary @menu.jpg http://127.0.0.1:50051/photo
curl http://127.0.0.1:50051/photo/<the id from the first answer>

To accept other computers, set PHOTO_TOKEN and pass --host. Clients then send "Authorization: Bearer <token>".
Photos are kept in memory only while they are being worked on. See docs/photo_translation.md.
"""
import argparse
import hmac
import io
import ipaddress
import json
import logging
import os
import queue
import re
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image

from translator import Cancelled, PhotoTranslator, download

MAX_BODY = 20 * 1024 * 1024
MAX_PIXELS = 100_000_000
MIN_TOKEN = 16
MAX_WAITING = 4
KEEP = 600  # seconds a result can be asked for
IDLE_TIMEOUT = 120  # seconds an answered client may take to ask again or hang up
FORMATS = {'image/jpeg': 'JPEG', 'image/png': 'PNG', 'image/webp': 'WEBP'}


class Job:
    def __init__(self, file):
        self.id = secrets.token_hex(16)
        self.file, self.error, self.cancelled, self.finished = file, None, False, None
        self.state, self.progress, self.size, self.scale, self.blocks = 'waiting', 0.0, (0, 0), 1.0, []

    def update(self, **values):
        for name, value in values.items():
            setattr(self, name, value)

    def check(self):
        if self.cancelled:
            raise Cancelled

    def describe(self):
        found = [{'text': block.text, 'translation': block.translation, 'draft': block.draft,
                  'boxes': [[[round(float(v) * self.scale, 1) for v in corner] for corner in line.box] for line in block.lines]}
                 for block in self.blocks]
        return {'state': self.state, 'progress': round(self.progress, 3), 'width': self.size[0], 'height': self.size[1],
                'blocks': found, 'error': self.error}


class Jobs:
    """Works on one photo at a time and remembers the results for a while."""

    def __init__(self, translator):
        self.translator, self.jobs, self.lock = translator, {}, threading.Lock()
        self.waiting = queue.Queue(MAX_WAITING)
        threading.Thread(target=self.work, daemon=True).start()

    def add(self, file):
        """Queue a photo and return its job, or None when too many are waiting."""
        job = Job(file)
        with self.lock:
            self.forget_old()
            try:
                self.waiting.put_nowait(job)
            except queue.Full:
                return None
            self.jobs[job.id] = job
        return job

    def get(self, job_id):
        with self.lock:
            self.forget_old()
            return self.jobs.get(job_id)

    def cancel(self, job_id):
        with self.lock:
            job = self.jobs.pop(job_id, None)
        if job:
            job.cancelled = True
        return job is not None

    def forget_old(self):
        now = time.monotonic()
        for job in list(self.jobs.values()):
            if job.finished and now - job.finished > KEEP:
                del self.jobs[job.id]

    def work(self):
        while True:
            job = self.waiting.get()
            try:
                job.check()
                self.translator.run(job.file, job)
            except Cancelled:
                pass
            except Exception:
                logging.exception('photo failed')
                job.update(error='the photo could not be translated, see the server log', state='failed')
            job.file, job.finished = None, time.monotonic()


class Handler(BaseHTTPRequestHandler):
    jobs, token = None, ''
    timeout = 30  # seconds a client may stall while sending its request
    protocol_version = 'HTTP/1.1'
    disable_nagle_algorithm = True

    def handle(self):
        super().handle()
        # NOTE let the client hang up first. A relay in between, such as a Tailscale subnet router, can lose
        # the end of an answer when the server closes right after sending it
        try:
            left = MAX_BODY
            while left > 0:
                data = self.rfile.read1(65536)
                if not data:
                    break
                left -= len(data)
        except OSError:
            pass

    def reply(self, status, body):
        body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Cache-Control', 'no-store')
        if self.close_connection:
            self.send_header('Connection', 'close')
        self.end_headers()
        self.wfile.write(body)
        self.connection.settimeout(IDLE_TIMEOUT)

    def refuse(self, status, reason):
        # the body was not read, so the connection cannot be used for another request
        if self.command == 'POST':
            self.close_connection = True
        self.reply(status, {'error': reason})

    def refused(self):
        sent = self.headers.get('Authorization', '')
        if self.token:
            if hmac.compare_digest(sent.encode('utf-8', 'replace'), 'Bearer {}'.format(self.token).encode()):
                return False
            self.refuse(401, 'missing or wrong token')
            return True
        # NOTE without a token, only answer to a local name, so a site cannot reach the server by pointing its own domain at 127.0.0.1
        host = self.headers.get('Host', '').rsplit(':', 1)[0]
        if host == 'localhost' or (host.startswith('127.') and host.replace('.', '').isdigit()):
            return False
        self.refuse(403, 'use 127.0.0.1 or localhost')
        return True

    def log_request(self, code='-', size='-'):
        # clients ask about once a second, keep that out of the log
        if self.command != 'GET':
            super().log_request(code, size)

    def job_id(self):
        match = re.fullmatch('/photo/([0-9a-f]{32})', self.path)
        return match and match.group(1)

    def do_GET(self):
        if self.path == '/health':
            return self.reply(200, {'status': 'ok', 'token_required': bool(self.token)})
        if self.refused():
            return None
        job = self.jobs.get(self.job_id())
        if not job:
            return self.refuse(404, 'not found')
        self.reply(200, job.describe())

    def do_DELETE(self):
        if self.refused():
            return None
        if not self.jobs.cancel(self.job_id()):
            return self.refuse(404, 'not found')
        self.reply(200, {'state': 'cancelled'})

    def do_POST(self):
        if self.path != '/photo':
            return self.refuse(404, 'not found')
        if self.refused():
            return None
        # NOTE a web page cannot send these types to another origin without asking first, so sites you visit cannot use the server
        expected = FORMATS.get(self.headers.get_content_type())
        if not expected:
            return self.refuse(415, 'send image/jpeg, image/png or image/webp')
        length = self.headers.get('Content-Length', '')
        if not length.isdecimal() or not 0 < int(length) <= MAX_BODY:
            return self.refuse(413, 'the photo is empty or larger than 20 MB')
        body = self.rfile.read(int(length))
        if len(body) < int(length):
            self.close_connection = True
            return None
        try:
            with Image.open(io.BytesIO(body), formats=[expected]) as image:
                width, height = image.size
        except Exception:
            return self.reply(400, {'error': 'this is not a photo I can open'})
        if width * height > MAX_PIXELS:
            return self.reply(413, {'error': 'the photo has more than 100 megapixels'})
        job = self.jobs.add(io.BytesIO(body))
        if not job:
            return self.reply(503, {'error': 'too many photos are waiting, try again shortly'})
        self.reply(202, {'id': job.id})


def check_access(host, token):
    """Return why this host and token must not be served, or None."""
    if token and len(token) < MIN_TOKEN:
        return 'PHOTO_TOKEN must have at least {} characters'.format(MIN_TOKEN)
    try:
        address = ipaddress.IPv4Address(host)
    except ValueError:
        return '--host must be an IPv4 address, e.g. 0.0.0.0'
    if not address.is_loopback and not token:
        return 'set PHOTO_TOKEN before listening on {}'.format(host)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--host', default='127.0.0.1', help='address to listen on, other than 127.0.0.1 needs PHOTO_TOKEN')
    parser.add_argument('--port', type=int, default=50051)
    parser.add_argument('--threads', type=int, default=min(16, len(os.sched_getaffinity(0))), help='processor threads to use')
    parser.add_argument('--download', action='store_true', help='fetch the models (about 7 GB) and stop')
    args = parser.parse_args()
    if args.download:
        return print('\n'.join(download()))
    token = os.environ.get('PHOTO_TOKEN', '').strip()
    problem = check_access(args.host, token)
    if problem:
        sys.exit(problem)
    # Pillow only warns up to twice this size, larger photos are refused above
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    Handler.token, Handler.jobs = token, Jobs(PhotoTranslator(args.threads))
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print('ready on http://{}:{}'.format(args.host, args.port), flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
