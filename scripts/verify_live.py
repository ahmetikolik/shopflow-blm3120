"""Real local-model verification. No scripted/fake provider or fallback is permitted here."""
# Gerçek Qwen + CrewAI ajanlarının uçtan uca çalıştığını doğrular.
# DOGRULA.cmd bu dosyayı çağırır. Testlerdeki ScriptedLLM bu akışta kullanılmaz.
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
import shutil
if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr,'reconfigure'): sys.stderr.reconfigure(encoding='utf-8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shopflow.config import ROOT, Settings, STAGES
from shopflow.workflow import Workflow
from shopflow.agents import Orchestrator
from shopflow.storage import write_json

def main():
    # Komut satırı seçenekleri açık onayları ve seçilecek gerçek modeli belirler.
    # --all-sizes: %10/%50/%100; --outliers keep: aykırı kayıtları koru.
    parser=argparse.ArgumentParser()
    parser.add_argument('--all-sizes',action='store_true')
    parser.add_argument('--approve-plan',action='store_true',required=True)
    parser.add_argument('--outliers',choices=['keep','remove'],required=True)
    parser.add_argument('--llm-url',default='http://127.0.0.1:11434')
    parser.add_argument('--model',default='qwen2.5:3b')
    args=parser.parse_args()
    summary=[]
    destination=ROOT/'artifacts'/'live_verification'
    destination.mkdir(parents=True,exist_ok=True)
    write_json(destination/'verification.json',{'status':'running','runs':[],
               'provider':'real Ollama','test_double':False})
    try:
        for fraction in ([.1,.5,1.] if args.all_sizes else [1.]):
            run_folder=destination/f'size_{fraction:.1f}'
            if run_folder.exists():
                # Önceki doğrulamayı ayrı klasöre arşivleriz. Taşıma yollarını önce
                # proje sınırı içinde olduklarını doğrulayarak kontrol ediyoruz.
                archive=ROOT/'artifacts'/'previous_verification'/time.strftime('%Y%m%d_%H%M%S')/run_folder.name
                boundary=(ROOT/'artifacts').resolve()
                if not run_folder.resolve().is_relative_to(boundary) or not archive.resolve().is_relative_to(boundary):
                    raise ValueError('Verification archive paths must remain inside project artifacts.')
                archive.parent.mkdir(parents=True,exist_ok=True)
                shutil.move(str(run_folder),str(archive))
            w=Workflow(Settings(fraction=fraction,llm_url=args.llm_url,model=args.model),run_folder)
            controller=Orchestrator(w)
            w.log.emit('cli_authorization',approval='Explicit --approve-plan and --outliers '+args.outliers)
            w.approve_plan()
            for stage in STAGES:
                # Altı aşamanın her birinde ana ajan gerçekten LLM'e danışır.
                # Algoritma aşamasına geçerken komuttaki keep/remove kararı uygulanır.
                if stage=='algorithms': w.decide_outliers(args.outliers=='remove')
                print(f'[{fraction:.0%}] {stage} ...',flush=True)
                controller.step()
                print(f'[{fraction:.0%}] {stage} OK',flush=True)
                write_json(destination/'progress.json',{'fraction':fraction,'completed':w.completed,'status':w.status})
            summary.append({'fraction':fraction,'folder':str(w.folder),'status':w.status,
                            'llm':w.log.llm_summary(),
                            'agent_seconds':{k:v.get('agent_seconds') for k,v in w.reports.items()}})
        # passed, bütün istenen veri boyutlarındaki ajan akışları başarıyla bittiğinde yazılır.
        write_json(destination/'verification.json',{'status':'passed','runs':summary,'provider':'real Ollama','test_double':False})
        print('GERCEK AJAN DOGRULAMASI TAMAMLANDI',flush=True)
    except Exception as exc:
        write_json(destination/'verification.json',{'status':'failed','runs':summary,'error':str(exc)})
        raise

if __name__=='__main__': main()
