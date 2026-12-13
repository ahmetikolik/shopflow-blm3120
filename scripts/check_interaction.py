"""Real natural-language planning and last-two-agent rerun regression check.
The initial state is prepared with computational tools; full live six-agent runs are separate.
"""
# Gerçek LLM ile iki Türkçe komutu kontrol eder: önce %10 veri, sonra eşik 0.3.
# İlk veri hazırlığı test için doğrudan araçlarla kurulur; son iki ajan gerçek LLM ile yürür.
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shopflow.config import ROOT,Settings,STAGES
from shopflow.workflow import Workflow
from shopflow.agents import Orchestrator
from shopflow.storage import write_json

def main(url='http://127.0.0.1:11434'):
    w=Workflow(Settings(llm_url=url),ROOT/'artifacts'/'interaction_check')
    try:
        c=Orchestrator(w)
        request="Eğitim verisinin yüzde 10'unu kullan, üç modeli karşılaştır, karar eşiği 0.5 olsun."
        initial,summary=c.plan(request)
        assert initial.fraction==.1 and initial.threshold==.5,(initial.to_dict(),summary)
        w.settings=initial;w.approve_plan()
        for stage in STAGES:
            # Başlangıç durumunu hazırlayan hesaplama adımları. Bu bölümün süreleri
            # 'gerçek altı ajan çalışması' olarak raporlanmaz; yöntem kayda yazılır.
            if stage=='algorithms':w.decide_outliers(False)
            w.execute(stage)
        original_hash=w.reports['filter']['split_sha256']
        # Eşik değiştiğinde veri ayrımının ve tahmin olasılıklarının korunup
        # korunmadığını karşılaştırabilmek için eski değerleri saklarız.
        original_predictions={k:v.copy() for k,v in w.probabilities.items()}
        c=Orchestrator(w)
        follow_up='Karar eşiğini 0.3 yap ve yalnızca son iki ajanı yeniden çalıştır.'
        revised,summary=c.plan(follow_up)
        assert revised.threshold==.3 and revised.fraction==.1,revised.to_dict()
        w.rerun(threshold=revised.threshold)
        w.settings=revised
        assert w.next_stage=='algorithms'
        w.approve_plan()
        c=Orchestrator(w)
        before=len(w.log.read())
        c.step();c.step()
        # Yalnızca algorithms ve evaluation başlamış olmalı; hazırlık aşamaları tekrarlanmamalı.
        events=w.log.read()[before:]
        starts=[e['target'] for e in events if e['kind']=='agent_start']
        assert starts==['algorithms','evaluation'],starts
        assert w.reports['filter']['split_sha256']==original_hash
        assert all(np.allclose(original_predictions[k],v) for k,v in w.probabilities.items())
        # Deterministik tekrar eğitiminde olasılıklar aynı kalırken eşik 0.3 olur.
        # Böylece değişenin veri/test ayrımı değil, karar kuralı olduğunu kontrol ederiz.
        assert all(row['threshold']==.3 for row in w.results)
        write_json(w.folder/'verification.json',{'status':'passed','provider':'real Ollama',
                   'initial_request':request,'follow_up':follow_up,'rerun_agents':starts,
                   'same_split':True,'same_probabilities':True,'new_threshold':.3,
                   'initial_preparation':'computational test fixture, not an LLM-agent run'})
        print('Natural-language planning + last-two-agent rerun: PASSED',flush=True)
    except Exception as exc:
        write_json(w.folder/'verification.json',{'status':'failed','error':str(exc)})
        raise

if __name__=='__main__':main()
