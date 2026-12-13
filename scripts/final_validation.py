"""Validate the final adapter, natural-language reruns, GUI, report and archive."""
# Bütün son kontrolleri sırayla çalıştıran yardımcı dosya.
# Günlük ders sunumunda uygulamayı açmak için BASLAT.cmd kullanılır.
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')

def main():
    # Önce devam eden doğrulamayı bekleyebilir; --start-now bu beklemeyi atlar.
    pending=ROOT/'artifacts'/'live_verification'/'verification.json'
    deadline=time.monotonic()+1200
    while '--start-now' not in sys.argv and pending.exists() and json.loads(pending.read_text(encoding='utf-8')).get('status')=='running':
        if time.monotonic()>deadline:raise TimeoutError('Previous verification did not finish.')
        time.sleep(1)
    time.sleep(2)
    from scripts.run_local_verification import main as local
    # İlk tur: gerçek ajanlarla üç veri boyutu. İkinci tur: doğal dille tekrar çalıştırma.
    print('FINAL ADAPTER: all three sizes',flush=True)
    sys.argv=['run_local_verification.py']
    local()
    print('NATURAL LANGUAGE + RERUN',flush=True)
    sys.argv=['run_local_verification.py','--interaction-only']
    local()
    print('REAL BROWSER + APPROVALS + EXPORTS + RERUN',flush=True)
    sys.argv=['run_local_verification.py','--ui-only']
    local()
    for script in ['check_project.py','write_prompts.py','capture_ui.py','build_report.py','package_project.py']:
        # Bir komut hata verirse check_call istisna üretir; sonraki adım başarıymış
        # gibi sürdürülmez. Böylece tamamlandı mesajı bütün kontrollerden sonra gelir.
        print('FINAL CHECK:',script,flush=True)
        subprocess.check_call([sys.executable,str(ROOT/'scripts'/script)],cwd=ROOT)
    print('FINAL VALIDATION PASSED',flush=True)

if __name__=='__main__':main()
