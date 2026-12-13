"""Gerçek tarayıcı + gerçek Qwen ile kullanıcı onayları ve çıktı indirmelerini doğrular."""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shopflow.config import DATA_PATH
from shopflow.storage import write_json


def wait_for_finished(page, run, threshold, reviews):
    # Tıklama tarayıcıda işlenirken önceki turun başarı mesajı kısa süre kalabilir.
    # Yeni ayarı ve gerçek ana ajan incelemelerini günlükten doğruladıktan sonra
    # arayüzün de tamamlanmasını bekleriz; eski bir ekranı başarı saymayız.
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        if page.get_by_test_id('stException').count():
            raise RuntimeError(page.get_by_test_id('stException').inner_text())
        try:
            state = json.loads((run / 'state.json').read_text(encoding='utf-8'))
            events = [json.loads(line) for line in (run / 'events.jsonl').read_text(encoding='utf-8').splitlines()]
            if state['status'] == 'error':
                raise RuntimeError(state['error'])
            if (state['status'] == 'finished' and len(state['completed']) == 6
                    and state['settings']['threshold'] == threshold
                    and sum(e['kind'] == 'main_report_review' for e in events) >= reviews):
                expect_button = page.get_by_role('button', name='Planı hazırla', exact=True)
                from playwright.sync_api import expect
                expect(expect_button).to_be_enabled(timeout=30000)
                page.get_by_text('Altı görev tamamlandı. Sonuçlar ekranından karşılaştırmaları inceleyebilirsiniz.', exact=True).wait_for()
                return state
        except json.JSONDecodeError:
            # Günlük/durum dosyası tam bu anda yazılıyor olabilir.
            pass
        page.wait_for_timeout(250)
    raise TimeoutError(f'UI workflow did not finish at threshold {threshold}.')


def main(url='http://127.0.0.1:11434'):
    from playwright.sync_api import sync_playwright

    folder = ROOT / 'artifacts' / 'ui_audit'
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / 'verification.json', {'status': 'running'})
    original_hash = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    previous = set((ROOT / 'artifacts' / 'runs').glob('*'))
    errors = []
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    stream = (folder / 'streamlit.log').open('w', encoding='utf-8')
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    server = subprocess.Popen(
        [sys.executable, '-m', 'streamlit', 'run', str(ROOT / 'app.py'),
         '--server.address', '127.0.0.1', '--server.port', str(port),
         '--server.headless', 'true', '--browser.gatherUsageStats', 'false'],
        cwd=ROOT, env=env, stdout=stream, stderr=stream,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    browser = page = None
    try:
        with sync_playwright() as playwright:
            # Kurulu tarayıcı kullanılır; doğrulama için indirme veya hesap girişi yapılmaz.
            cached = Path.home() / 'AppData/Local/ms-playwright'
            candidates = sorted(cached.glob('chromium_headless_shell-*/chrome-headless-shell-win64/chrome-headless-shell.exe'))
            browser = (playwright.chromium.launch(headless=True, executable_path=str(candidates[-1]))
                       if candidates else playwright.chromium.launch(headless=True, channel='msedge'))
            page = browser.new_page(viewport={'width': 1440, 'height': 1200}, device_scale_factor=1)
            page.set_default_timeout(30000)
            page.on('pageerror', lambda error: errors.append(str(error)))
            for _ in range(45):
                try:
                    page.goto(f'http://127.0.0.1:{port}', timeout=5000)
                    break
                except Exception:
                    if server.poll() is not None: raise RuntimeError('Streamlit stopped before startup.')
                    time.sleep(1)
            page.get_by_text('UCI veri kaynağı', exact=True).wait_for(timeout=60000)
            assert page.get_by_test_id('stException').count() == 0
            page.get_by_text('İş akışı', exact=True).click()
            address = page.get_by_role('textbox', name='Model adresi', exact=True)
            address.fill(url)
            address.press('Enter')
            request = page.get_by_role('textbox', name='Ana ajana isteğin', exact=True)
            request.fill("Eğitim verisinin yüzde 10'unu kullan. Üç modeli karşılaştır, karar eşiği 0.5 olsun.")
            request.press('Tab')
            plan = page.get_by_role('button', name='Planı hazırla', exact=True)
            plan.click()
            approve = page.get_by_role('button', name='Onayla ve başlat', exact=True)
            approve.wait_for(timeout=180000)
            new_folders = set((ROOT / 'artifacts' / 'runs').glob('*')) - previous
            # Başka bir süreçte çalışan birim testlerinin oluşturduğu klasörleri
            # bu tarayıcı oturumuna ait çalışma sanmayız.
            new_folders = {path for path in new_folders if (path / 'state.json').exists()
                           and json.loads((path / 'state.json').read_text(encoding='utf-8'))['settings']['llm_url'] == url}
            assert len(new_folders) == 1, 'Expected one new UI workflow.'
            run = new_folders.pop()
            state = json.loads((run / 'state.json').read_text(encoding='utf-8'))
            assert state['completed'] == [] and not state['approved_plan']
            approve.click()
            remove = page.get_by_role('button', name='Eğitim kopyasından çıkar', exact=True)
            remove.wait_for(timeout=300000)
            state = json.loads((run / 'state.json').read_text(encoding='utf-8'))
            assert state['completed'] == ['transform', 'filter', 'features', 'outliers']
            assert state['outlier_decision'] is None
            assert state['settings']['fraction'] == .1
            assert hashlib.sha256(DATA_PATH.read_bytes()).hexdigest() == original_hash
            page.screenshot(path=str(folder / 'outlier_approval.png'))
            remove.click()
            state = wait_for_finished(page, run, .5, 6)
            assert state['status'] == 'finished' and len(state['completed']) == 6
            assert state['outlier_decision'] == 'remove'
            assert state['reports']['algorithms']['excluded_training_rows'] == state['reports']['outliers']['outliers_found']
            split = state['reports']['filter']['split_sha256']
            first = pd.read_csv(run / 'predictions.csv')
            first_metrics = pd.read_csv(run / 'metrics.csv')
            assert len(first_metrics) == 3 and (first_metrics.threshold == .5).all()
            page.screenshot(path=str(folder / 'completed_workflow.png'))
            print('UI: plan approval, outlier approval and six real agents PASSED', flush=True)

            page.get_by_text('Sonuçlar', exact=True).click()
            page.get_by_role('heading', name='Karşılaştırma tablosu', exact=True).wait_for()
            csv_button = page.get_by_role('button', name='Ölçümleri CSV indir', exact=True)
            with page.expect_download() as download:
                csv_button.click()
            download.value.save_as(str(folder / 'ui_comparison.csv'))
            downloaded = pd.read_csv(folder / 'ui_comparison.csv')
            assert np.allclose(downloaded.f1, first_metrics.f1)
            with page.expect_download() as download:
                page.get_by_role('button', name='Tüm sonuçları ve grafikleri indir', exact=True).click()
            download.value.save_as(str(folder / 'ui_results.zip'))
            with zipfile.ZipFile(folder / 'ui_results.zip') as archive:
                assert archive.testzip() is None
                assert {'metrics.csv', 'events.jsonl', 'plots/comparison.png'} <= set(archive.namelist())
            page.screenshot(path=str(folder / 'results.png'))
            print('UI: results, CSV export and chart ZIP export PASSED', flush=True)

            page.get_by_text('İş akışı', exact=True).click()
            request = page.get_by_role('textbox', name='Ana ajana isteğin', exact=True)
            request.fill('Karar eşiğini 0.3 yap ve yalnızca son iki ajanı yeniden çalıştır.')
            request.press('Tab')
            plan.click()
            approve.wait_for(timeout=180000)
            approve.click()
            state = wait_for_finished(page, run, .3, 8)
            assert state['status'] == 'finished' and state['settings']['threshold'] == .3
            assert state['reports']['filter']['split_sha256'] == split
            events = [json.loads(line) for line in (run / 'events.jsonl').read_text(encoding='utf-8').splitlines()]
            starts = [event['target'] for event in events if event['kind'] == 'agent_start']
            assert starts == ['transform', 'filter', 'features', 'outliers', 'algorithms', 'evaluation', 'algorithms', 'evaluation']
            second = pd.read_csv(run / 'predictions.csv')
            assert np.array_equal(first.row_id, second.row_id)
            assert np.allclose(first.iloc[:, 2:], second.iloc[:, 2:])
            assert hashlib.sha256(DATA_PATH.read_bytes()).hexdigest() == original_hash
            assert not errors and page.get_by_test_id('stException').count() == 0
            # Geçici kullanıcı çalışmaları teslim edilmez. Denetlenen son turun
            # kanıtlarını bu kalıcı doğrulama klasörüne ayrıca kopyalarız.
            for name in ['state.json', 'events.jsonl', 'metrics.csv', 'significance.csv',
                         'test_ids.csv', 'predictions.csv', 'llm_summary.json']:
                (folder / name).write_bytes((run / name).read_bytes())
            page.screenshot(path=str(folder / 'rerun_completed.png'))
            write_json(folder / 'verification.json', {
                'status': 'passed', 'provider': 'real Ollama', 'run_folder': str(run),
                'plan_approval_required': True, 'outlier_approval_required': True,
                'all_six_agents': True, 'outlier_exclusion': True, 'csv_export': True,
                'zip_export': True, 'last_two_agents_rerun': True,
                'unchanged_test_split': True, 'unchanged_raw_csv': True, 'browser_errors': errors})
            print('UI: natural-language last-two-agent rerun PASSED', flush=True)
            browser.close()
            browser = None
    except Exception as exc:
        write_json(folder / 'verification.json', {'status': 'failed', 'error': str(exc), 'browser_errors': errors})
        raise
    finally:
        server.terminate()
        try: server.wait(timeout=10)
        except subprocess.TimeoutExpired: server.kill()
        stream.close()


if __name__ == '__main__':
    main()
