"""Run a separate local Ollama process and the verifier in the same execution context."""
# Ayrı bir Ollama sürecini 11435 portunda açıp doğrulamayı onun üzerinden çalıştırır.
# Normal uygulamanın varsayılan 11434 portundan ayrıdır; mevcut model dosyalarını kullanır.
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request
import json

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main():
    # Çocuk süreç için ayrı ortam ayarları oluşturulur. OLLAMA_NOPRUNE,
    # sunucunun kullanılmayan model dosyalarını budamasını kapatır.
    executable=shutil.which('ollama') or str(Path.home()/'AppData/Local/Programs/Ollama/ollama.exe')
    env=os.environ.copy()
    env['OLLAMA_HOST']='127.0.0.1:11435'
    env['OLLAMA_MODELS']=os.environ.get('OLLAMA_MODELS',str(Path.home()/'.ollama'/'models'))
    env['OLLAMA_NOPRUNE']='true'
    log=(ROOT/'artifacts'/'local_ollama.log').open('w',encoding='utf-8')
    server=subprocess.Popen([executable,'serve'],env=env,stdout=log,stderr=log,
                            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    try:
        # Sunucu hazır olmadan LLM çağrısı yapılmaması için bağlantı kontrolü.
        for _ in range(20):
            if server.poll() is not None:
                log.flush()
                raise RuntimeError((ROOT/'artifacts'/'local_ollama.log').read_text(encoding='utf-8')[-4000:])
            try:
                with urllib.request.urlopen('http://127.0.0.1:11435/api/tags',timeout=1) as response:
                    print('Local Ollama ready:',response.status,flush=True)
                    break
            except Exception:time.sleep(.5)
        else:raise RuntimeError('The isolated local Ollama server could not be reached.')
        if '--ui-only' in sys.argv:
            # Tarayıcıdaki gerçek düğmeler, onaylar ve indirmelerle uçtan uca kontrol.
            from scripts.check_live_ui import main as verify
            verify(url='http://127.0.0.1:11435')
        elif '--interaction-only' in sys.argv:
            # Sadece doğal dille planlama ve son iki ajanı yeniden çalıştırma deneyi.
            from scripts.check_interaction import main as verify
            verify(url='http://127.0.0.1:11435')
        else:
            from scripts.verify_live import main as verify
            sys.argv=['verify_live.py','--all-sizes','--approve-plan','--outliers','keep',
                      '--llm-url','http://127.0.0.1:11435']
            verify()
    finally:
        # Başarıda da hatada da kendi açtığımız modeli bellekten boşaltıp sunucuyu kapatırız.
        try:
            request=urllib.request.Request('http://127.0.0.1:11435/api/generate',
                data=json.dumps({'model':'qwen2.5:3b','keep_alive':0}).encode(),
                headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(request,timeout=15) as response:response.read()
        except Exception:pass
        server.terminate()
        try:server.wait(timeout=10)
        except subprocess.TimeoutExpired:server.kill()
        log.close()

if __name__=='__main__':main()
