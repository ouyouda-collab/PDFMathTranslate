"""Cross-process pacing without a persistent cooldown for the unofficial Google endpoint."""
from contextlib import contextmanager
import logging
from pathlib import Path
import sqlite3
import threading
import time

import requests

logger = logging.getLogger(__name__)
STATE_PATH = Path(__file__).resolve().parent.parent / 'pdf2zh_files' / '.google-rate.sqlite3'
_thread_locks = {}
_thread_locks_guard = threading.Lock()


class GoogleRateLimitError(requests.HTTPError):
    def __init__(self, response):
        self.status_code = 429
        super().__init__(
            'Google HTTP 429：本次翻译已停止。可随时再次点击 Translate 手动重试，程序不设置冷却等待。',
            response=response,
        )


class GoogleRequestGate:
    def __init__(self, path=None, interval=1.0):
        self.path = Path(path) if path is not None else STATE_PATH
        self.interval = interval

    @contextmanager
    def request(self):
        # Waiting threads must not each start SQLite's 120-second busy timer.
        # A paced request can take 60 seconds; multiple paragraphs used to
        # starve each other and silently fall back to untranslated text.
        with _thread_locks_guard:
            lock = _thread_locks.setdefault(str(self.path.resolve()), threading.Lock())
        with lock:
            with self._request() as state:
                yield state

    @contextmanager
    def _request(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Keep the transaction open through the network call: all workers share
        # one in-flight request. OS releases the lock if a worker crashes.
        db = sqlite3.connect(self.path, timeout=120, isolation_level=None)
        try:
            db.execute('CREATE TABLE IF NOT EXISTS rate (id INTEGER PRIMARY KEY, next_at REAL, until_at REAL, strikes INTEGER, last_429 REAL)')
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT next_at, until_at, strikes, last_429 FROM rate WHERE id=1').fetchone()
            state = dict(zip(('next_at', 'until_at', 'strikes', 'last_429'), row or (0, 0, 0, 0)))
            now = time.time()
            # Discard cooldown/backoff written by older versions. Only the
            # ordinary request spacing survives between manually started jobs.
            if state['until_at'] or state['strikes']:
                state['next_at'] = 0
            state['until_at'] = 0
            state['strikes'] = 0
            delay = max(0, state['next_at'] - now)
            if delay:
                logger.info('Google request pacing: waiting %.1f seconds', delay)
                time.sleep(delay)
            # Commit a minimum gap even on a timeout/invalid response.
            state['next_at'] = time.time() + self.interval
            try:
                yield state
            finally:
                db.execute('INSERT OR REPLACE INTO rate VALUES (1, ?, ?, ?, ?)',
                           tuple(state[k] for k in ('next_at', 'until_at', 'strikes', 'last_429')))
                db.commit()
        finally:
            db.close()


class AdaptiveGoogleGate:
    """Per-job concurrent slots; a 429 wave halves the cap once, without cooldown."""
    def __init__(self, max_workers=1, state_path=None):
        import json
        self.maximum = max(1, int(max_workers))
        self.limit = self.maximum
        self.state_path = Path(state_path) if state_path else None
        if self.state_path:
            try:
                self.limit = max(1, min(self.maximum, int(json.loads(self.state_path.read_text())['limit'])))
            except (OSError, ValueError, KeyError, TypeError):
                pass
        self.condition = threading.Condition()
        self.active = 0
        self.generation = 0
        self.error = None

    @contextmanager
    def request(self):
        with self.condition:
            while self.active >= self.limit and self.error is None:
                self.condition.wait()
            if self.error is not None:
                raise self.error
            self.active += 1
            generation = self.generation
        try:
            yield generation
        finally:
            with self.condition:
                self.active -= 1
                self.condition.notify_all()

    def limited(self, generation, reason="HTTP 429"):
        import json
        with self.condition:
            if generation == self.generation:
                previous = self.limit
                self.limit = max(1, self.limit // 2)
                self.generation += 1
                if self.state_path:
                    temporary = self.state_path.with_suffix('.tmp')
                    temporary.write_text(json.dumps({'limit': self.limit}))
                    temporary.replace(self.state_path)
                logger.warning('Google %s: concurrency %s -> %s (maximum %s)',
                               reason, previous, self.limit, self.maximum)
            self.condition.notify_all()

    def stop(self, error):
        with self.condition:
            self.error = error
            self.condition.notify_all()
