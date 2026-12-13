# Diğer modüller, sonuçları ve olay günlüklerini kaydetmek için bu dosyayı kullanır.
# JSON bir sözlük/tabloyu saklama biçimi; JSONL ise her satırında ayrı bir JSON olayı
# bulunan günlük biçimidir. Böylece bütün süreç bittikten sonra da izlenebilir.
import json
import threading
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

def safe_json(value):
    # NumPy'nin int/float türleri ve Path nesneleri doğrudan JSON'a çevrilemeyebilir.
    # item() normal Python sayısı, str(Path) dosya yolu metni üretir.
    if hasattr(value, 'item'): return value.item()
    if isinstance(value, Path): return str(value)
    raise TypeError(type(value).__name__)

def write_json(path, value):
    # Önce aynı klasörde benzersiz bir geçici dosyaya yazarız. Windows'ta bir
    # okuyucu hedef dosyayı açık tutuyorsa atomik değiştirme kısa süre engellenebilir.
    # Sınırlı yeniden deneme bu geçici kilidi karşılar; kalıcı hatayı gizlemez.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, ensure_ascii=False, indent=2, default=safe_json)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     prefix=path.name+'.', suffix='.tmp', delete=False) as stream:
        temp = Path(stream.name)
        stream.write(content)
    try:
        for attempt in range(20):
            try:
                temp.replace(path)
                break
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(.05)
    finally:
        temp.unlink(missing_ok=True)

class EventLog:
    # Bir çalışmanın bütün olaylarını aynı events.jsonl dosyasında toplar.
    # Lock, farklı thread'lerin aynı anda yazıp satırları birbirine karıştırmasını önler.
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()

    def emit(self, kind, agent='system', **payload):
        # kind olay türüdür (ör. llm_call); payload ise o olaya ait ek alanlardır.
        # UTC zaman damgasıyla hangi ajanın ne zaman ne yaptığı takip edilir.
        event = {'timestamp': datetime.now(timezone.utc).isoformat(), 'kind': kind,
                 'agent': agent, **payload}
        with self.lock:
            with (self.folder/'events.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(event, ensure_ascii=False, default=safe_json)+'\n')
        return event

    def read(self):
        # Canlı izleme sırasında son satır henüz tamamlanmamış olabilir.
        # Çözülemeyen satırı o okumada atlarız; sonraki okumada tamamı yeniden görülür.
        path = self.folder/'events.jsonl'
        if not path.exists(): return []
        result = []
        for line in path.read_text(encoding='utf-8').splitlines():
            try: result.append(json.loads(line))
            except json.JSONDecodeError: continue
        return result

    def llm_summary(self):
        # Yalnızca gerçek LLM çağrısı olaylarını ajan adına göre gruplar.
        # Araç çalışma süresi ile LLM'de geçen süre ayrı ölçümlerdir.
        result = {}
        for e in self.read():
            if e['kind'] != 'llm_call': continue
            row = result.setdefault(e['agent'], {'calls': 0, 'seconds': 0., 'errors': 0})
            row['calls'] += 1
            row['seconds'] += e['duration_seconds']
            row['errors'] += bool(e.get('error'))
        return result
