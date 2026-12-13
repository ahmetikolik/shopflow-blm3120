"""Run meaningful correctness checks and record an explicit exit-code receipt."""
# Otomatik testleri çalıştırır; stdout, stderr ve çıkış kodunu ayrı kaydeder.
# exit code=0 başarılı; sıfırdan farklı değer başarısız kontrol anlamındadır.
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
env=os.environ.copy()
env['PYTHONIOENCODING']='utf-8'
result=subprocess.run([sys.executable,'-m','pytest','-q'],cwd=ROOT,env=env,
                      capture_output=True,text=True,encoding='utf-8',errors='replace')
(ROOT/'artifacts'/'test_results.txt').write_text(result.stdout,encoding='utf-8')
(ROOT/'artifacts'/'test_stderr.log').write_text(result.stderr,encoding='utf-8')
# Daha önceki tarayıcı kontrolünün kaydı varsa doğrulama özetine de eklenir.
browser=ROOT/'report'/'screenshots'/'browser_check.json'
checks={'pytest_exit_code':result.returncode,'pytest_summary':result.stdout.strip().splitlines()[-1],
        'browser':json.loads(browser.read_text()) if browser.exists() else None}
(ROOT/'artifacts'/'validation.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
print(json.dumps(checks))
raise SystemExit(result.returncode)
