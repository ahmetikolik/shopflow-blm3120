"""Create the named submission archive, excluding caches, failed traces and machine logs."""
# Kaynak kodu, raporu ve seçili kanıt dosyalarını hocanın istediği isimde ZIP'e toplar.
# Git verisi, önbellekler, geçici günlükler ve gerçek .env dosyaları pakete alınmaz.
from pathlib import Path
import hashlib
import json
import zipfile
ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT.parent/'deliverables'
EXCLUDED={'.git','__pycache__','.pytest_cache','.venv','test_cache','previous_verification','qa'}

def main():
    DEST.mkdir(exist_ok=True)
    target=DEST/'TP_23011071_22011042.zip'
    included=[]
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for path in sorted(ROOT.rglob('*')):
            # relative, dosyanın proje içindeki yoludur; ZIP içinde de klasör yapısı korunur.
            relative=path.relative_to(ROOT)
            if not path.is_file() or any(part in EXCLUDED for part in relative.parts):continue
            if path.suffix in {'.pyc','.log','.tmp'} or (path.name.startswith('.env') and path.name!='.env.example'):continue
            if relative.parts[:2]==('artifacts','runs'):continue
            if path.name in ['pagination_check.json']:continue
            arc=Path('purchase_agents')/relative
            z.write(path,str(arc));included.append(str(arc))
    with zipfile.ZipFile(target) as z:
        # Arşiv tekrar açılarak bozuk dosya olup olmadığı ve zorunlu iki dosya kontrol edilir.
        assert z.testzip() is None
        assert 'purchase_agents/app.py' in z.namelist()
        assert 'purchase_agents/report/Final_Report.pdf' in z.namelist()
    (DEST/'package_manifest.json').write_text(json.dumps({'file':target.name,'files':len(included),
        'bytes':target.stat().st_size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()},indent=2))
    print(target,'files:',len(included),'bytes:',target.stat().st_size)

if __name__=='__main__':main()
