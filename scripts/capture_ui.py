"""Capture the real Streamlit UI using a local headless Chromium installation."""
# Uygulamayı yerelde açıp üç gerçek ekranın görüntüsünü rapor için kaydeder.
# Playwright, tarayıcıda gezinme/tıklama işlemlerini otomatik yürütür.
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]

def main():
    from playwright.sync_api import sync_playwright
    dest=ROOT/'report'/'screenshots'
    dest.mkdir(parents=True,exist_ok=True)
    with socket.socket() as sock:
        # Boş bir yerel port seçilir; açık başka bir uygulamanın portuyla çakışılmaz.
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    out=(ROOT/'artifacts'/'ui_server.log').open('w',encoding='utf-8')
    server=subprocess.Popen([sys.executable,'-m','streamlit','run',str(ROOT/'app.py'),
                             '--server.address','127.0.0.1','--server.port',str(port),
                             '--server.headless','true','--browser.gatherUsageStats','false'],
                            cwd=ROOT,stdout=out,stderr=out,
                            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    try:
        with sync_playwright() as p:
            browser_paths=sorted((Path.home()/'AppData/Local/ms-playwright').glob('chromium_headless_shell-*/chrome-headless-shell-win64/chrome-headless-shell.exe'))
            if browser_paths: browser=p.chromium.launch(headless=True,executable_path=str(browser_paths[-1]))
            else: browser=p.chromium.launch(headless=True,channel='msedge')
            page=browser.new_page(viewport={'width':1440,'height':1080},device_scale_factor=1)
            errors=[]
            page.on('pageerror',lambda error:errors.append(str(error)))
            # Ekran tam yüklenmeden fotoğraf çekmemek için başlık/düğmeleri bekleriz.
            for _ in range(45):
                try:
                    page.goto(f'http://127.0.0.1:{port}',timeout=5000)
                    break
                except Exception:time.sleep(1)
            page.get_by_role('heading',name='Bir oturum. Satın alma ihtimali.').wait_for(timeout=60000)
            page.get_by_text('UCI veri kaynağı',exact=True).wait_for(timeout=60000)
            page.wait_for_timeout(1200)
            page.screenshot(path=str(dest/'01_dataset.png'),full_page=True)
            page.get_by_text('İş akışı',exact=True).click()
            page.get_by_role('heading',name='Hedefi yaz. Ajanlar çalışsın.').wait_for()
            page.get_by_text('Bir görev yazarak ilk çalışmayı başlatın.',exact=True).wait_for()
            page.wait_for_timeout(1000)
            page.screenshot(path=str(dest/'02_workflow.png'),full_page=True)
            page.get_by_text('Sonuçlar',exact=True).click()
            page.get_by_role('heading',name='Aynı test. Üç farklı yaklaşım.').wait_for()
            page.get_by_text('Karşılaştırma tablosu',exact=True).wait_for()
            page.get_by_text('Tüm sonuçları ve grafikleri indir',exact=True).wait_for(timeout=60000)
            page.wait_for_timeout(1500)
            page.screenshot(path=str(dest/'03_results.png'),full_page=True)
            (dest/'browser_check.json').write_text(__import__('json').dumps({'errors':errors,'screens':3}),encoding='utf-8')
            print('Screenshots:',dest,'page errors:',errors)
            browser.close()
    finally:
        # Kontrol için açılan Streamlit sunucusu işlem sonunda kapatılır.
        server.terminate()
        try:server.wait(timeout=10)
        except subprocess.TimeoutExpired:server.kill()
        out.close()

if __name__=='__main__':main()
