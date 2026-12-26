"""Keeps CosyVoice2-Yue loaded and answers speech requests from this computer only.

python yue_server.py --prompt-wav my_voice.wav
curl -H 'Content-Type: application/json' -d '{"text": "你好"}' http://127.0.0.1:50050/tts -o out.wav
"""
import argparse
import io
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from yue_tts import YueTTS, add_model_args

MAX_BODY = 64 * 1024


class Handler(BaseHTTPRequestHandler):
    tts, lock = None, threading.Lock()

    def reply(self, status, body, content_type='text/plain; charset=utf-8'):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply(200, b'ok') if self.path == '/health' else self.reply(404, b'not found')

    def do_POST(self):
        import soundfile
        if self.path != '/tts':
            return self.reply(404, b'not found')
        # NOTE a web page cannot send this type to another origin without asking first, so sites you visit cannot use the server
        if self.headers.get_content_type() != 'application/json':
            return self.reply(415, b'send application/json')
        try:
            length = int(self.headers.get('Content-Length', 0))
            if not 0 < length <= MAX_BODY:
                return self.reply(413, b'body is empty or too large')
            request = json.loads(self.rfile.read(length))
            text, speed, seed = request['text'], float(request.get('speed', 1.0)), int(request.get('seed', 0))
            if not isinstance(text, str) or not text.strip() or not 0.5 <= speed <= 2.0:
                raise ValueError
        except (ValueError, KeyError, TypeError, AttributeError):
            return self.reply(400, b'expected {"text": "...", "speed": 0.5 to 2.0, "seed": 0}')
        try:
            # one sentence at a time, the card has memory for one
            with self.lock:
                speech = self.tts.speak(text, speed, seed)
        except Exception:
            logging.exception('synthesis failed')
            return self.reply(500, b'synthesis failed, see the server log')
        if len(speech) == 0:
            return self.reply(400, b'nothing to say')
        wav = io.BytesIO()
        soundfile.write(wav, speech, self.tts.sample_rate, format='WAV')
        self.reply(200, wav.getvalue(), 'audio/wav')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--port', type=int, default=50050)
    add_model_args(parser)
    args = parser.parse_args()
    Handler.tts = YueTTS(args)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print('ready on http://127.0.0.1:{}'.format(args.port), flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
