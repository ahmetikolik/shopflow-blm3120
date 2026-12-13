import json
# HTTP yanıtını küçük bir test nesnesiyle taklit ederek gönderilen şemayı kontrol eder.
# Gerçek araç gözlemi öncesi ve sonrası final_answer izninin farklı olması beklenir.
import pytest
from shopflow.agents import LoggedLLM
from shopflow.config import Settings
from shopflow.storage import EventLog

@pytest.mark.parametrize('observed',[False,True])
def test_structured_action_schema_and_exact_transport_log(tmp_path,monkeypatch,observed):
    # observed=False araçtan önceyi; True ise başarılı gerçek sonuç biçimi geldikten sonrayı sınar.
    sent=[]
    response={'action':'final_answer' if observed else 'compute_filter',
              'arguments':{} if observed else {'parameters_json':'{}'},
              'answer':'The actual report was checked.' if observed else ''}
    class Reply:
        def raise_for_status(self):pass
        def json(self):return {'message':{'content':json.dumps(response)}}
    class Session:
        def post(self,url,**kwargs):sent.append(kwargs['json']);return Reply()
        def close(self):pass
    monkeypatch.setattr('shopflow.agents.requests.Session',Session)
    log=EventLog(tmp_path)
    llm=LoggedLLM(Settings(),log,'filter')
    messages=[{'role':'system','content':'Tool Name: compute_filter'},
              {'role':'user','content':'Run the assigned task.'}]
    if observed:messages.append({'role':'assistant','content':'Action: compute_filter\nObservation: {"rows_after":12205,"tool_seconds":0.001}'})
    result=llm.call(messages)
    actions=sent[0]['format']['properties']['action']['enum']
    assert ('final_answer' in actions)==observed
    if observed:assert actions==['final_answer']
    assert ('Final Answer:' in result)==observed
    assert ('Action: compute_filter' in result)==(not observed)
    event=log.read()[0]
    assert json.loads(event['answer'])==response
    assert event['returned_answer']==result
    assert event['response_schema']==sent[0]['format']
