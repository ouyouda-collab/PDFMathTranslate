"""Use the open GUI's native fetch, as Readest does, for Google requests.

The authenticated loopback bridge only exchanges translation jobs. It cannot
fetch arbitrary URLs or read files. Existing Google pacing wraps every job.
"""
import json
import os
from pathlib import Path
import queue
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import requests


class BrowserJobs:
    def __init__(self):
        self.lock = threading.Lock()
        self.available = threading.Condition(self.lock)
        self.jobs = {}
        self.pending = queue.Queue()
        self.last_poll = 0

    def submit(self, payload, timeout=50):
        with self.lock:
            if time.monotonic() - self.last_poll > 10:
                raise RuntimeError('Google 浏览器通道未连接：请刷新并保持翻译网页打开，再重试。')
            key = secrets.token_hex(16)
            job = {'payload': payload, 'event': threading.Event(), 'result': None}
            self.jobs[key] = job
            self.pending.put(key)
            self.available.notify()
        try:
            if not job['event'].wait(timeout):
                raise TimeoutError('Google 浏览器请求超时，请保持翻译网页打开后重试。')
            return job['result']
        finally:
            with self.lock:
                self.jobs.pop(key, None)

    def poll(self, timeout=0):
        deadline = time.monotonic() + timeout
        with self.available:
            self.last_poll = time.monotonic()
            while True:
                while not self.pending.empty():
                    key = self.pending.get_nowait()
                    if key in self.jobs:
                        return {'id': key, **self.jobs[key]['payload']}
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                # Release the lock while idle; submit wakes us immediately.
                self.available.wait(remaining)
                self.last_poll = time.monotonic()

    def complete(self, key, result):
        with self.lock:
            job = self.jobs.get(key)
            if job is None or job['event'].is_set():
                return False
            self.last_poll = time.monotonic()
            job['result'] = result
            job['event'].set()
            return True


def browser_response(text, source, target):
    url = os.environ.get('PDF2ZH_GOOGLE_BROWSER_URL')
    if not url:
        return None
    with requests.Session() as session:
        session.trust_env = False  # loopback IPC must never go through a proxy
        reply = session.post(url + '/translate', headers={
            'Authorization': 'Bearer ' + os.environ['PDF2ZH_GOOGLE_BROWSER_TOKEN']},
            json={'text': text, 'source': source, 'target': target}, timeout=55)
        reply.raise_for_status()
        data = reply.json()
    if data.get('error'):
        message = str(data['error'])
        if "超时" in message or "timeout" in message.lower() or "timed out" in message.lower():
            raise requests.Timeout(message)
        if "Google 浏览器请求失败" in message:
            raise requests.ConnectionError(message)
        raise RuntimeError(message)
    response = requests.Response()
    response.status_code = int(data['status'])
    response.url = 'https://translate.googleapis.com/translate_a/single'
    response.reason = requests.status_codes._codes.get(response.status_code, ['unknown'])[0]
    response._content = data['body'].encode('utf-8')
    response.headers.update(data.get('headers') or {})
    return response


def start_browser_bridge(gui_port):
    jobs = BrowserJobs()
    token = secrets.token_urlsafe(32)
    origins = {f'http://{host}:{gui_port}' for host in ('localhost', '127.0.0.1', '[::1]', '[::]')}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # never log document text or credentials

        def reply(self, status, data):
            body = json.dumps(data).encode()
            self.send_response(status)
            origin = self.headers.get('Origin')
            if origin in origins:
                self.send_header('Access-Control-Allow-Origin', origin)
                self.send_header('Vary', 'Origin')
            self.send_header('Access-Control-Allow-Headers', 'Authorization, Content-Type')
            self.send_header('Access-Control-Allow-Methods', 'POST, OPTIONS')
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_OPTIONS(self):
            self.reply(200 if self.headers.get('Origin') in origins else 403, {})

        def do_POST(self):
            origin = self.headers.get('Origin')
            if (origin is not None and origin not in origins) or not secrets.compare_digest(
                    self.headers.get('Authorization', ''), 'Bearer ' + token):
                self.reply(403, {})
                return
            try:
                size = int(self.headers.get('Content-Length', 0))
                if not 0 < size <= 256000:
                    raise ValueError('invalid request size')
                payload = json.loads(self.rfile.read(size))
                if self.path == '/poll':
                    result = jobs.poll(timeout=2.5)
                elif self.path == '/result':
                    result = jobs.complete(payload['id'], payload['result'])
                elif self.path == '/translate':
                    if not all(isinstance(payload.get(k), str) for k in ('text', 'source', 'target')):
                        raise ValueError('invalid translation job')
                    if len(payload['text']) > 5000:
                        raise ValueError('translation job too long')
                    result = jobs.submit({k: payload[k] for k in ('text', 'source', 'target')})
                else:
                    self.reply(404, {})
                    return
                self.reply(200, result)
            except (RuntimeError, TimeoutError) as error:
                self.reply(200, {'error': str(error)})
            except (ValueError, KeyError, TypeError):
                self.reply(400, {'error': 'Invalid bridge request'})

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{server.server_port}'
    os.environ['PDF2ZH_GOOGLE_BROWSER_URL'] = url
    os.environ['PDF2ZH_GOOGLE_BROWSER_TOKEN'] = token
    script = Path(__file__).with_name('google_browser.js').read_text()
    return script.replace('__BRIDGE_URL__', json.dumps(url)).replace('__BRIDGE_TOKEN__', json.dumps(token)), server
