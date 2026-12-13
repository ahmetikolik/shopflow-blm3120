import inspect
# Çalışan koddaki promptları ve prompt kuran metotların kaynaklarını PROMPTS.md'ye çıkarır.
# Bu sayede hocaya verilen prompt belgesi, kodun güncel metinlerinden üretilebilir.
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shopflow.agents import COMMON, MAIN_RULES, TASK_RULES, Orchestrator, LoggedLLM
from shopflow.config import ROOT

parts=['# Application prompts\n\nCrewAI also adds its own ReAct tool schema and conversation history. The exact transmitted prompts and responses are in events.jsonl.\n',
       '## Common instructions\n\n'+COMMON+'\n',
       '## Main Agent role and goal\n\n'+MAIN_RULES+'\n',
       '## Main Agent backstory\n\n'+COMMON+MAIN_RULES+'\n']
for stage,rule in TASK_RULES.items():
    # Altı görev ajanının rol ve kural metinleri ayrı ayrı belgelenir.
    parts.append(f'## {stage} agent goal\n\n{rule}\n\nBackstory:\n\n{COMMON} You never start or delegate to any other agent.\n')
for name in ['run_task','step','plan']:
    # inspect.getsource, metodun kaynak kodunu okur; metodu çalıştırmaz.
    parts.append('## Dynamic prompt construction: '+name+'\n\n```python\n'+inspect.getsource(getattr(Orchestrator,name))+'```\n')
parts.append('## Provider protocol, observation review and JSON action schema\n\n```python\n'+inspect.getsource(LoggedLLM.call)+'```\n')
(ROOT/'PROMPTS.md').write_text('\n'.join(line.rstrip() for line in '\n'.join(parts).splitlines())+'\n',encoding='utf-8')
