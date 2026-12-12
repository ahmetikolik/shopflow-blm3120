"""Run on the user's computer; download the attributed public data and start Ollama."""
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def main():
    required = ['crewai', 'pandas', 'numpy', 'sklearn', 'scipy', 'streamlit',
                'matplotlib', 'psutil', 'requests', 'reportlab']
    if any(importlib.util.find_spec(m) is None for m in required):
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', str(ROOT/'requirements.txt')])
    data = ROOT/'data'/'online_shoppers_intention.csv'
    data.parent.mkdir(exist_ok=True)
    if not data.exists():
        url = 'https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip'
        print('UCI veri seti indiriliyor...')
        with urllib.request.urlopen(url, timeout=90) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        name = next(n for n in archive.namelist() if n.endswith('online_shoppers_intention.csv'))
        data.write_bytes(archive.read(name))
    import pandas as pd
    frame = pd.read_csv(data)
    assert len(frame) == 12330 and 'Revenue' in frame, 'Veri dosyasi dogrulanamadi.'
    print(f'Veri hazir: {len(frame):,} kayit / {len(frame.columns)-1} ozellik')
    ollama = shutil.which('ollama')
    if not ollama:
        print('Ollama bulunamadi. https://ollama.com adresinden kurun; sonra tekrar calistirin.')
        return
    def available():
        try:
            with urllib.request.urlopen('http://127.0.0.1:11434/api/tags', timeout=2) as r:
                return json.load(r)
        except Exception:
            return None
    if available() is None:
        flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        subprocess.Popen([ollama, 'serve'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=flags)
        for _ in range(20):
            if available() is not None:
                break
            time.sleep(1)
    models = available()
    if models is None:
        raise RuntimeError('Ollama baslatilamadi. Ollama uygulamasini acip tekrar deneyin.')
    if not any(m['name'] == 'qwen2.5:3b' for m in models.get('models', [])):
        subprocess.check_call([ollama, 'pull', 'qwen2.5:3b'])
    print('Kurulum tamam. BASLAT.cmd dosyasini acabilirsiniz.')

if __name__ == '__main__':
    main()
