import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

def safe_json(value):
    if hasattr(value, 'item'): return value.item()
    if isinstance(value, Path): return str(value)
    raise TypeError(type(value).__name__)

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=safe_json), encoding='utf-8')
    temp.replace(path)

class EventLog:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()

    def emit(self, kind, agent='system', **payload):
        event = {'timestamp': datetime.now(timezone.utc).isoformat(), 'kind': kind,
                 'agent': agent, **payload}
        with self.lock:
            with (self.folder/'events.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(event, ensure_ascii=False, default=safe_json)+'\n')
        return event

    def read(self):
        path = self.folder/'events.jsonl'
        if not path.exists(): return []
        result = []
        for line in path.read_text(encoding='utf-8').splitlines():
            try: result.append(json.loads(line))
            except json.JSONDecodeError: continue
        return result

    def llm_summary(self):
        result = {}
        for e in self.read():
            if e['kind'] != 'llm_call': continue
            row = result.setdefault(e['agent'], {'calls': 0, 'seconds': 0., 'errors': 0})
            row['calls'] += 1
            row['seconds'] += e['duration_seconds']
            row['errors'] += bool(e.get('error'))
        return result
