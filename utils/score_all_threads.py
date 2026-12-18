#!/usr/bin/env python3
"""score_all.py with less memory: API calls run in threads instead of one process per call.

swiss_ai.bounded_stream starts a new Python process (~100 MB) for every request; on this 4 GB
machine many parallel calls run out of memory. Requests, scorer files and provenance hashes are
unchanged; only the way a call is isolated differs. Same arguments as score_all.py.
"""
import queue
import sys
import threading
from pathlib import Path

TOOLKIT = Path(__file__).resolve().parent.parent / 'command_line_scoring'
sys.path.insert(0, str(TOOLKIT))
import swiss_ai        # noqa: E402


class Out:
    def __init__(self):
        self.q = queue.Queue()

    def send(self, message):
        self.q.put(message)

    def close(self):
        pass


def bounded_stream(options, request, *, worker=None):
    transport = {'api_key': options.api_key, 'base_url': options.endpoint,
                 'timeout': options.timeout, 'max_retries': options.retries}
    out = Out()
    threading.Thread(target=worker or swiss_ai._worker, args=(out, transport, request), daemon=True).start()
    try:
        response = out.q.get(timeout=options.timeout)
    except queue.Empty:
        raise swiss_ai.ExamError(f'Swiss AI request exceeded the {options.timeout:g}-second wall-clock deadline')
    if not response['ok']:
        status = response.get('http_status')
        raise swiss_ai.ExamError(f"{response['message']} ({f'HTTP {status}' if status else response['error_type']})")
    return response


swiss_ai.bounded_stream = bounded_stream

if __name__ == '__main__':
    import score_all
    raise SystemExit(score_all.main())
