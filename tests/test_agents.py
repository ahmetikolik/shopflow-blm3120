"""Protocol test uses a clearly labelled scripted double, never shipped as a runtime provider."""
# Bu dosyadaki ScriptedLLM yalnızca otomatik test dublörüdür; gerçek uygulamanın
# LoggedLLM sınıfı farklıdır. Gerçek Qwen çağrı kanıtları verify_live.py ile alınır.
import re
from crewai import BaseLLM
from shopflow.agents import Orchestrator,normalize_react
from shopflow.config import Settings, STAGES
from shopflow.workflow import Workflow

class ScriptedLLM(BaseLLM):
    # Beklenen araç çağrısı / son yanıt sırasını önceden belirleyerek, ağ bağlantısına
    # ihtiyaç olmadan gerçek CrewAI ajanlarının yönetim mantığını test ederiz.
    def __init__(self,settings,log,agent_name):
        super().__init__(model='TEST_DOUBLE_NOT_A_LANGUAGE_MODEL')
        self.log,self.agent_name,self.calls=log,agent_name,0
    def supports_function_calling(self): return False
    def supports_stop_words(self): return False
    def call(self,messages,**kwargs):
        self.calls+=1
        text=str(messages)
        if self.calls%2==0:
            result='Thought: The tool returned successfully.\nFinal Answer: Verified the tool report.'
        elif self.agent_name=='main_agent':
            stage=re.findall(r'Next required stage: (\w+)',text)[-1]
            result=f'Thought: Start the next required task.\nAction: start_{stage}_agent\nAction Input: {{}}'
        else:
            result=f'Thought: Compute the assigned stage.\nAction: compute_{self.agent_name}\nAction Input: {{}}'
        self.log.emit('llm_call',self.agent_name,model=self.model,messages=messages,answer=result,
                      duration_seconds=0.,test_double=True)
        return result

def test_seven_real_agent_objects_and_guarded_sequential_protocol(tmp_path):
    # Yedi ajan nesnesini, sırayı, onayda durmayı ve alt ajanların delegasyon yasağını kontrol eder.
    w=Workflow(Settings(fraction=.1,forest_trees=10),tmp_path/'run')
    c=Orchestrator(w,llm_factory=ScriptedLLM)
    assert len(c.task_agents)==6
    assert all(not a.allow_delegation for a in c.task_agents.values())
    assert len(c.main_agent.tools)==6
    w.approve_plan()
    for stage in STAGES[:4]:
        c.step()
        assert w.completed[-1]==stage
    assert c.step() is None
    w.decide_outliers(False)
    c.step();c.step()
    assert w.status=='finished'
    events=w.log.read()
    assert [e['target'] for e in events if e['kind']=='agent_start']==STAGES
    assert len([e for e in events if e['kind']=='main_report_review'])==6
    assert len(w.log.llm_summary())==7

def test_repair_only_explicit_model_selected_tool_call():
    text='I now know the final answer\nFinal Answer: Action: start_algorithms_agent\nAction Input: {"instruction":"Train the approved models"}'
    repaired=normalize_react(text,'main_agent')
    assert 'Final Answer:' not in repaired
    assert 'Action: start_algorithms_agent' in repaired
    assert 'Train the approved models' in repaired
    assert normalize_react(text,'filter')==text
    assert normalize_react('Final Answer: 10000 rows','filter')=='Final Answer: 10000 rows'
    for wrapped in [
        'Thought: Start\nAction: start_outliers_agent\nAction Input: {}\nThought: Finished\nFinal Answer:',
        'Final Answer: \n```\nAction: start_outliers_agent\nAction Input: {}\n```']:
        assert 'Final Answer:' not in normalize_react(wrapped,'main_agent')

def test_tool_free_fabricated_report_is_rejected_then_retried(tmp_path):
    # Bilerek uydurulmuş 99999 satırlık rapor döndürülür; araç çalışmadan kabul edilmemelidir.
    class PrematureLLM(ScriptedLLM):
        def __init__(self,*args):
            super().__init__(*args)
            self.premature=False
        def call(self,messages,**kwargs):
            if self.agent_name=='filter' and not self.premature:
                self.premature=True
                return 'Thought: Done\nFinal Answer: 99999 rows, no duplicates.'
            return super().call(messages,**kwargs)
    w=Workflow(Settings(fraction=.1,forest_trees=10),tmp_path/'run')
    c=Orchestrator(w,llm_factory=PrematureLLM)
    w.approve_plan();c.step();c.step()
    assert w.reports['filter']['duplicates_removed']==125
    assert w.reports['filter']['rows_after']==12205
    rejected=[e for e in w.log.read() if e['kind']=='report_rejected']
    assert len(rejected)==1 and rejected[0]['agent']=='filter'

def test_failed_llm_review_cannot_mark_a_stage_complete(tmp_path):
    # Hesap bitse bile LLM incelemesi hata verirse aşamanın geri alınmasını doğrular.
    import pytest
    class FailedReviewLLM(ScriptedLLM):
        def call(self,messages,**kwargs):
            if self.agent_name=='filter' and self.calls%2==1:
                self.calls+=1
                raise RuntimeError('Simulated model review failure')
            return super().call(messages,**kwargs)
    w=Workflow(Settings(fraction=.1,forest_trees=10),tmp_path/'run')
    c=Orchestrator(w,llm_factory=FailedReviewLLM)
    w.approve_plan();c.step()
    with pytest.raises(RuntimeError):c.step()
    assert w.completed==['transform']
    assert w.next_stage=='filter'
    assert 'filter' not in w.reports
    assert w.status=='error'
