"""Validate the final adapter, natural-language reruns, GUI, report and archive."""
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')

def main():
    pending=ROOT/'artifacts'/'live_verification'/'verification.json'
    deadline=time.monotonic()+1200
    while '--start-now' not in sys.argv and pending.exists() and json.loads(pending.read_text(encoding='utf-8')).get('status')=='running':
        if time.monotonic()>deadline:raise TimeoutError('Previous verification did not finish.')
        time.sleep(1)
    time.sleep(2)
    from scripts.run_local_verification import main as local
    print('FINAL ADAPTER: all three sizes',flush=True)
    sys.argv=['run_local_verification.py']
    local()
    print('NATURAL LANGUAGE + RERUN',flush=True)
    sys.argv=['run_local_verification.py','--interaction-only']
    local()
    for script in ['check_project.py','write_prompts.py','capture_ui.py','build_report.py','package_project.py']:
        print('FINAL CHECK:',script,flush=True)
        subprocess.check_call([sys.executable,str(ROOT/'scripts'/script)],cwd=ROOT)
    print('FINAL VALIDATION PASSED',flush=True)

if __name__=='__main__':main()
