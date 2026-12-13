"""Seven real CrewAI Agents. Only the supervisor can call the six dispatch tools."""
# Projenin ajan katmanı: 1 ana ajan ve 6 görev ajanı burada kurulur.
# Akış: kullanıcı isteği -> ana ajan -> görev ajanı -> hesaplama aracı -> rapor.
# LLM, hangi eylemin yapılacağını seçer. Veriyi hazırlama, model eğitimi ve
# başarı sayıları workflow.py / data.py / metrics.py içindeki Python araçlarından gelir.
import json
import os
import re
import time
from typing import Any, Type

# Yerel çalışmada kütüphanelerin isteğe bağlı telemetrisini kapatıyoruz.
os.environ.setdefault('CREWAI_TELEMETRY_ENABLED', 'false')
os.environ.setdefault('OTEL_SDK_DISABLED', 'true')

import requests
from crewai import Agent, BaseLLM, Task
from crewai.tools import BaseTool
from pydantic import BaseModel, Field
from .config import STAGES, TITLES, Settings

# Prompt, ajana verilen görev ve kurallar metnidir. COMMON bütün ajanlarda ortak,
# TASK_RULES görev ajanına özel, MAIN_RULES ise ana ajana özel talimatları tutar.
# Bu metinler İngilizce bırakılmıştır; çalışan modelin aynı talimatları alması korunur.
COMMON = ('Use tools for ALL computations. Never invent measurements or report numbers absent from a tool result. '
          'Do not read or transmit the dataset to the language model. Only paths, counts, summary statistics, '
          'and tool reports are available. Never execute code or open arbitrary files. '
          'Use the ReAct format exactly: Thought: ... then Action: exact_tool_name then Action Input: {}. '
          'After observing a successful result, respond with Thought: ... and Final Answer: your report. '
          'Never invent an Observation. Do not repeat a successful tool call.')

TASK_RULES = {
    'transform': 'Load the approved CSV; normalize types and missing values. Report records and features before/after.',
    'filter': 'Remove invalid and exact duplicate rows before a seeded stratified split. Report all removals and split sizes.',
    'features': 'Fit imputation, scaling and one-hot encoding on training rows only; include total duration and pages. Report feature counts.',
    'outliers': 'Detect training sessions above the approved total-duration quantile. Report cutoff and count. Do NOT remove any row.',
    'algorithms': 'Respect the recorded user outlier decision. Train Logistic Regression, Decision Tree, Random Forest on the same prepared data. Report parameters, runtime and sampled memory.',
    'evaluation': 'Evaluate all three on the identical untouched hold-out. Report purchase-class precision, recall, F1, accuracy, ROC-AUC, AP, bootstrap F1 intervals and paired McNemar tests.'
}
MAIN_RULES = ('You supervise six task agents. The only allowed order is transform, filter, features, outliers, '
              'algorithms, evaluation. Start exactly ONE next task agent per request, wait for its report, '
              'check its status and required fields, and then finish this turn. Retry a failed task within the '
              'same stage if appropriate. Never start another stage in the same turn. '
              'Respect plan and outlier approvals. You have no computational tool; your tools start task agents. '
              'If a report failed or is incomplete, state that explicitly. Never silently skip a stage. ')

def normalize_react(answer, agent_name):
    # Bir metin yanıtında araç adı ve parametreleri zaten açıkça varsa, onları
    # CrewAI'nin beklediği Action / Action Input biçimine yerleştirir.
    # Burada yeni bir araç seçilmez; modelin yazdığı çağrı izin listesiyle kontrol edilir.
    """Normalize an explicit valid model-selected tool call, discarding extra formatting.
    The action and its arguments must already exist verbatim in the model response.
    No tool is chosen by this adapter.
    """
    match=re.search(r'\bAction:\s*([a-z_]+)\s*\n\s*Action Input:\s*',answer)
    if not match:return answer
    tool=match.group(1)
    allowed={f'start_{s}_agent' for s in STAGES} if agent_name=='main_agent' else {'compute_'+agent_name}
    if tool not in allowed:return answer
    try:
        params,_=json.JSONDecoder().raw_decode(answer[match.end():].lstrip())
    except json.JSONDecodeError:return answer
    if not isinstance(params,dict):return answer
    return f'Thought: Execute the tool selected in my response.\nAction: {tool}\nAction Input: '+json.dumps(params)

class LoggedLLM(BaseLLM):
    # BaseLLM'den türeyen adaptör, CrewAI ile gerçek model sunucusu arasındaki köprüdür.
    # 'Logged' denmesinin nedeni her isteği, yanıtı, süreyi ve hatayı kaydetmesidir.
    """Local Ollama (default), or an explicitly configured OpenAI-compatible endpoint."""
    def __init__(self, settings, log, agent_name):
        # Her ajanın ayrı adıyla aynı yerel modele bağlanması, günlükte hangi
        # isteğin hangi ajandan geldiğini ayırt etmemizi sağlar.
        super().__init__(model=settings.model, temperature=0.)
        self.settings = settings
        self.event_log = log
        self.agent_name = agent_name

    # Sağlayıcının native tool API'si yerine, modelin JSON kararını CrewAI'nin
    # metin tabanlı araç protokolüne çeviriyoruz. Hesabı yine gerçek araç çalıştırır.
    def supports_function_calling(self): return False
    def supports_stop_words(self): return True
    def get_context_window_size(self): return 16000

    def call(self, messages, tools=None, callbacks=None, available_functions=None,
             from_task=None, from_agent=None, response_model=None, **kwargs):
        # Tek bir metin de gelse, konuşma geçmişi de gelse aynı mesaj listesi biçimine çevir.
        # tool_mode: CrewAI'nin araç listeli ajan konuşması mı, düz planlama isteği mi?
        if isinstance(messages, str): messages = [{'role': 'user', 'content': messages}]
        serializable = [{'role': m.get('role', 'user'), 'content': str(m.get('content', ''))} for m in messages]
        tool_mode=any(m['role']=='system' and 'Tool Name:' in m['content'] for m in serializable)
        response_schema=None
        if tool_mode:
            # Observation, aracın gerçekten çalıştıktan sonra döndürdüğü gözlemdir.
            # Sistem promptundaki örnek kelimeyi değil, assistant geçmişindeki araç
            # sonucunu arıyoruz. Böylece araç çağrısı olmadan başarı raporu verilemez.
            observations=[m['content'].split('Observation:',1)[1].strip() for m in serializable
                          if m['role']=='assistant' and '\nObservation:' in m['content']]
            actual_observation=bool(observations)
            successful_observation=False
            if observations:
                try:
                    observation,_=json.JSONDecoder().raw_decode(observations[-1])
                    successful_observation=(isinstance(observation,dict) and
                        (observation.get('status')=='ok' or 'tool_seconds' in observation))
                except json.JSONDecodeError:pass
            actions=([f'start_{s}_agent' for s in STAGES] if self.agent_name=='main_agent'
                     else ['compute_'+self.agent_name])
            # Ana ajan alt ajanları başlatabilir; görev ajanı yalnızca kendi hesabını
            # çağırabilir. Hesap başarıyla bitince bu turda geriye rapor incelemesi kalır.
            if successful_observation:
                # The scoped task has one computational operation. Its successful report
                # closes that operation; an LLM review is required before the next turn.
                actions=['final_answer']
            elif actual_observation:actions.append('final_answer')
            # JSON şeması yanıtın biçimini sınırlar:
            # action = seçilen araç veya final_answer; arguments = parametre sözlüğü;
            # answer = kısa inceleme. Araç adı serbest metin içinde kaybolmaz.
            # Uzunluk sınırları, modelin bütün tabloyu kopyalayıp yanıtı yarıda kesmesini önler.
            response_schema={'type':'object','properties':{
                'action':{'type':'string','enum':actions},
                'arguments':{'type':'object','properties':(
                    {'instruction':{'type':'string','maxLength':300}} if self.agent_name=='main_agent'
                    else {'parameters_json':{'type':'string','maxLength':300}}),
                    'additionalProperties':False},
                'answer':{'type':'string','maxLength':350}},'required':['action','arguments','answer'],
                'additionalProperties':False}
        # CrewAI appends the real tool Observation to an assistant message. Qwen's chat
        # template can treat a final assistant turn as completed and immediately emit EOS.
        # Open a user turn explicitly so the model reviews the observed tool result.
        if serializable and serializable[-1]['role'] == 'assistant':
            # Araç sonucundan sonra yeni bir kullanıcı turu açmak, yerel modelin
            # konuşma bitti sanıp boş yanıt döndürmesini önlemek için kullanılır.
            serializable.append({'role':'user','content':
                'The preceding message includes the actual tool Observation. Review that result now. '
                'If successful, do not call the same tool again: return Thought: followed by '
                'Final Answer: with a factual report. If the tool failed, explain or retry within your authorized task. '
                'Do not generate an Observation yourself.'})
        if tool_mode:
            # JSON protokolünü modelin göreceği mesajda da açıklıyoruz. Bu ek metin,
            # aracın sonucuna bakıp kısa bir son yanıt vermesini ister.
            serializable.append({'role':'user','content':
                'OUTPUT PROTOCOL: Return a JSON object with action, arguments (object), and answer (string). '
                'This JSON protocol replaces the textual ReAct formatting instructions. '
                'Choose one permitted action: '+', '.join(actions)+'. '
                'For computation use arguments {"parameters_json":"{}"}; for starting a task agent use '
                '{"instruction":"a concise instruction"}. Never put a tool name inside answer instead of action. '
                'The runtime will convert your selected action to the tool-call protocol. '
                'If final_answer is permitted and the preceding tool succeeded, choose it and give a concise factual review. '
                'Do not repeat all feature names or model parameters; the exact tool report is already retained.'})
        start, answer, error = time.perf_counter(), '', None
        session = requests.Session()
        # Yerel model bağlantısında ortamın proxy ayarlarını otomatik devralmayız.
        session.trust_env = False
        try:
            if self.settings.llm_backend == 'ollama':
                # /api/chat gerçek Ollama çağrısıdır. 8192, bu isteğin bağlam boyutudur.
                # Gönderilenler mesaj/ayar/özetlerdir; ham CSV ve X matrisi burada yoktur.
                # temperature=0 değişkenliği azaltır; her ortamda bit düzeyinde aynı
                # yanıtın garantisi olarak yorumlanmamalıdır.
                payload={
                    'model': self.settings.model, 'messages': serializable, 'stream': False,
                    'keep_alive': '15m', 'options': {'temperature': 0, 'num_ctx': 8192, 'num_predict': 900,
                                                   'stop': ['\nObservation:']}
                }
                # Ollama'ya şemayı göndererek geçerli action alanı üretmesini istiyoruz.
                if response_schema:payload['format']=response_schema
                response = session.post(self.settings.llm_url.rstrip('/')+'/api/chat', json=payload,
                                        timeout=(5, self.settings.timeout))
                response.raise_for_status()
                body = response.json()
                answer = body['message']['content']
                usage = {k: body.get(k) for k in ['prompt_eval_count', 'eval_count', 'total_duration']}
            else:
                # Kullanıcı OpenAI uyumlu başka bir uç nokta seçerse bu yol kullanılır.
                # Anahtar varsa ortam değişkeninden okunur; kaynak koda yazılmaz.
                from openai import OpenAI
                client = OpenAI(api_key=os.environ.get('LLM_API_KEY', 'local'),
                                base_url=self.settings.llm_url, timeout=self.settings.timeout, max_retries=0)
                extra={'response_format':{'type':'json_object'}} if tool_mode else {}
                result = client.chat.completions.create(model=self.settings.model, messages=serializable,
                                                        temperature=0, max_tokens=900,**extra)
                answer = result.choices[0].message.content or ''
                usage = result.usage.model_dump() if result.usage else {}
            if not answer.strip():
                # Boş bir yanıt başarı sayılmaz. Bir kez düzeltme isteği gönderilir;
                # ikinci boş yanıtta hata yükseltilir. Uydurulmuş sonuç üretilmez.
                error = 'Empty model response'
                if not kwargs.get('_empty_retry'):
                    return self.call(serializable+[{'role':'user','content':
                        'Your previous response was empty. Produce a nonempty answer in the required output format, '
                        'using only the information already provided.'}],_empty_retry=True)
                raise RuntimeError('The language model returned an empty response twice. See events.jsonl.')
            if tool_mode:
                # Modelin seçtiği action ve arguments ayrıştırılır. Aşağıdaki dönüşüm
                # yalnızca biçim çevirisidir; hangi aracı seçeceğine LLM karar vermiştir.
                decision=json.loads(answer)
                action=decision['action']
                arguments=decision.get('arguments',{})
                if action not in actions or not isinstance(arguments,dict):
                    raise ValueError('Model selected an invalid structured action.')
                if action=='final_answer':
                    # İşlem sonucu gözlendiğinde, bu turu rapor incelemesiyle kapatır.
                    normalized='Thought: Review the actual tool result.\nFinal Answer: '+decision.get('answer','Reviewed tool report.')
                else:
                    normalized='Thought: Execute the model-selected action.\nAction: '+action+'\nAction Input: '+json.dumps(arguments)
            else:
                normalized=normalize_react(answer,self.agent_name)
            return normalized
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            # finally, API hatasında da çalışır: başarısız çağrılar da gizlenmeden kaydedilir.
            # Ham yanıt ile CrewAI'ye iletilen biçim ayrı alanlarda tutulur.
            self.event_log.emit('llm_call', self.agent_name, model=self.settings.model,
                                backend=self.settings.llm_backend, messages=serializable, answer=answer,
                                duration_seconds=time.perf_counter()-start, error=error,
                                usage=locals().get('usage', {}),returned_answer=locals().get('normalized',answer),
                                response_schema=response_schema)
            session.close()

class OperationInput(BaseModel):
    # Pydantic şeması, hesaplama aracının kabul ettiği giriş biçimini tanımlar.
    # parameters_json='{}', kullanıcının onayladığı mevcut ayarları kullan demektir.
    parameters_json: str = Field(default='{}', description='Optional JSON parameters; must match the user-approved settings. Use {} for approved defaults.')

class DataOperation(BaseTool):
    # Bir görev ajanının kullanabileceği gerçek hesaplama aracıdır.
    # Aynı sınıftan altı farklı aşama için araç oluşturulur (compute_transform vb.).
    name: str = 'compute_stage'
    description: str = 'Compute this agent task using approved settings and return exact measured results.'
    args_schema: Type[BaseModel] = OperationInput
    workflow: Any = Field(exclude=True)
    stage: str

    def _run(self, parameters_json='{}'):
        # LLM'nin onaylı ayarları kendiliğinden değiştirmesini önleriz.
        params = json.loads(parameters_json)
        approved = self.workflow.settings.to_dict()
        if not isinstance(params, dict) or any(k not in approved or approved[k] != v for k, v in params.items()):
            raise ValueError('Parameters must match the approved plan. Use {} to apply that plan.')
        if self.stage in self.workflow.completed:
            # Aynı çağrı tekrar geldiyse hesaplamayı çoğaltmadan kayıtlı raporu döndür.
            return json.dumps(self.workflow.reports[self.stage], ensure_ascii=False)
        return json.dumps(self.workflow.execute(self.stage), ensure_ascii=False)

class StartInput(BaseModel):
    # Ana ajanın görev ajanına ilettiği kısa talimatın giriş şemasıdır.
    instruction: str = Field(default='', description='A concise instruction to this task agent; only approved settings may be used.')

class StartTaskAgent(BaseTool):
    # Ana ajanın araçları doğrudan model eğitmez; ilgili görev ajanını başlatır.
    # Böylece 'bir ajan her şeyi yaptı' yerine ayrı görev ajanları kurulmuş olur.
    name: str = 'start_task'
    description: str = 'Start one task agent and wait for its exact measured report.'
    args_schema: Type[BaseModel] = StartInput
    controller: Any = Field(exclude=True)
    stage: str

    def _run(self, instruction=''):
        return self.controller.run_task(self.stage, instruction)

class Orchestrator:
    # Ana ajan ile görev ajanlarını birbirine bağlayan yönetici sınıf.
    # Workflow verileri/sonuçları, Orchestrator ise ajanları ve izin verilen turu tutar.
    def __init__(self, workflow, llm_factory=LoggedLLM):
        self.workflow, self.llm_factory = workflow, llm_factory
        self.allowed_stage = None
        self.task_agents = {}
        for stage, title in zip(STAGES, TITLES):
            # Her aşamaya bir araç ve bir gerçek CrewAI Agent nesnesi kurulur.
            # tools=[tool] ve allow_delegation=False, alt ajanın kendi işiyle sınırlanmasını sağlar.
            tool = DataOperation(name='compute_'+stage, workflow=workflow, stage=stage,
                                 description=TASK_RULES[stage]+' This tool uses only approved local data.')
            self.task_agents[stage] = Agent(role=title+' Agent', goal=TASK_RULES[stage],
                backstory=COMMON+' You never start or delegate to any other agent.',
                llm=llm_factory(workflow.settings, workflow.log, stage), tools=[tool],
                allow_delegation=False, verbose=False, cache=False, max_iter=4,
                max_retry_limit=0, max_execution_time=workflow.settings.timeout*5)
        # Ana ajana altı başlatma aracı verilir. Örnek: start_filter_agent.
        # Görev ajanlarına birbirlerini başlatma araçları verilmez.
        dispatch = [StartTaskAgent(name='start_'+stage+'_agent', description=TASK_RULES[stage],
                                  controller=self, stage=stage) for stage in STAGES]
        self.main_agent = Agent(role='Main Agent', goal=MAIN_RULES,
            backstory=COMMON+MAIN_RULES, llm=llm_factory(workflow.settings, workflow.log, 'main_agent'),
            tools=dispatch, allow_delegation=False, verbose=False, cache=False,
            max_iter=5, max_retry_limit=0, max_execution_time=workflow.settings.timeout*8)

    def run_task(self, stage, instruction=''):
        # Bu metodun çağrılabilmesi için step() o aşamaya izin vermiş olmalıdır.
        # LLM yanlış ajanı seçse bile aşama atlatılmaz.
        if stage != self.allowed_stage:
            return json.dumps({'status': 'error', 'error': f'Only {self.allowed_stage} is authorized in this turn.'})
        w = self.workflow
        if stage in w.completed:
            return json.dumps({'status': 'ok', 'stage': stage, 'report': w.reports[stage]})
        w.log.emit('agent_start', 'main_agent', target=stage, instruction=instruction)
        # Alt ajana işi, onaylı ayarları ve hesaplama aracını kullanma zorunluluğunu anlatırız.
        start = time.perf_counter()
        description=(TASK_RULES[stage]+'\nApproved settings: '+json.dumps(w.settings.to_dict())+
                    '\nSupervisor instruction: '+instruction+
                    f'\nThere is NO data result yet. Your FIRST response MUST call compute_{stage}. '
                    'Use Action Input: {"parameters_json": "{}"}. '
                    'A Final Answer before the tool Observation will be rejected. '
                    'Only after a successful tool result may you finish with the measured report.')
        try:
            narrative = ''
            for attempt in range(3):
                # Model aracı çağırmadan bir rapor yazarsa reddedilir ve en fazla
                # üç denemelik geri bildirim verilir. Sayılar araçtan gelmelidir.
                task = Task(description=description,expected_output=
                    f'First call compute_{stage}; then return the observed tool report. No invented values.',
                    agent=self.task_agents[stage])
                # CrewAI 1.12 reuses the executor; reset its step budget per task.
                self.task_agents[stage].agent_executor = None
                try:
                    narrative = self.task_agents[stage].execute_task(task)
                except Exception:
                    raise
                if stage in w.completed: break
                w.log.emit('report_rejected',stage,attempt=attempt+1,
                           reason='No computational tool call; all unverified numbers rejected.',raw_answer=str(narrative))
                description += (f'\nVALIDATION FAILED: your previous answer was rejected because you did not call '
                    f'compute_{stage}. No measurement exists. Respond with Thought: I must use the tool. '
                    f'Action: compute_{stage}\nAction Input: {{"parameters_json": "{{}}"}}. '
                    'Do not write a Final Answer until after observing the actual tool result.')
            if stage not in w.completed: raise RuntimeError('Agent skipped its data tool after three validated attempts.')
            # Ajan süresi = LLM konuşmaları + araç hesabı + yönetim gideri.
            # Bu, yalnızca model.fit süresiyle aynı ölçüm değildir.
            w.reports[stage]['agent_seconds'] = time.perf_counter()-start
            w.log.emit('agent_report', stage, target='main_agent', report=w.reports[stage], narrative=str(narrative))
            w.save()
            return json.dumps({'status': 'ok', 'stage': stage, 'report': w.reports[stage]})
        except Exception as exc:
            # Hesap yapılmış olsa bile ajanın rapor incelemesi başarısızsa aşama
            # tamamlandı listesinde tutulmaz; yeniden denenebilmesi sağlanır.
            if stage in w.completed and w.completed[-1]==stage:
                w.completed.pop()
                w.reports.pop(stage,None)
                w.save()
            w.log.emit('agent_error', stage, error=str(exc))
            return json.dumps({'status': 'error', 'stage': stage, 'error': str(exc)})

    def step(self):
        # Ana ajanın TEK turunu yürütür: bir görev ajanını başlat, raporu al, incele.
        # Bir sonraki göreve geçmek için dış döngü bu metodu tekrar çağırır.
        w = self.workflow
        if not w.approved_plan: raise PermissionError('Approve the plan first.')
        stage = w.next_stage
        if stage is None: return None
        if stage == 'algorithms' and w.outlier_decision is None:
            # Dördüncü aşamadan sonra kullanıcının çıkar/koru kararı beklenir.
            w.status = 'awaiting_outlier_approval'
            w.save()
            return None
        # Bu tur için izinli aşama; tur bitince finally içinde sıfırlanır.
        self.allowed_stage = stage
        w.status = 'agent_running:'+stage
        w.save()
        before = len(w.completed)
        # Ana ajana ham veri yerine önceki raporların kısa özetleri verilir.
        summary = {name: {k:v for k,v in report.items() if k not in ['feature_names','metrics','models']}
                   for name, report in w.reports.items()}
        task = Task(description=(f'Completed stages: {w.completed}. Next required stage: {stage}. '
                    f'Previous verified reports: {json.dumps(summary)}. '
                    f'User approved plan: {w.approved_plan}. Outlier decision: {w.outlier_decision}. '
                    f'Call start_{stage}_agent exactly once; wait for its report, check it, then Final Answer. '
                    'Do not start any later stage. Do not answer without a task-agent call.'),
                    expected_output='A checked report of the next task agent, or a clear failure explanation.',
                    agent=self.main_agent)
        try:
            answer = ''
            for attempt in range(2):
                self.main_agent.agent_executor = None
                try:
                    answer = self.main_agent.execute_task(task)
                except Exception:
                    raise
                if len(w.completed) == before+1: break
                w.log.emit('report_rejected','main_agent',stage=stage,attempt=attempt+1,
                           reason='The required task agent has not completed its tool.')
                task.description += (f'\nVALIDATION FAILED: {stage} has not completed. '
                                      f'Call start_{stage}_agent again and inspect its real report.')
            # 'Bitti' demesi yeterli değildir: tam bir yeni aşamanın hesaplanmış
            # olduğunu completed listesi üzerinden ayrıca kontrol ederiz.
            if len(w.completed) != before+1:
                raise RuntimeError(f'Main agent did not complete {stage}. See events.jsonl for the actual LLM response.')
            w.log.emit('main_report_review', 'main_agent', stage=stage, answer=str(answer))
            if w.next_stage is None:
                write_summary(w)
            return w.reports[stage]
        except Exception as exc:
            if len(w.completed)>before:
                w.completed=w.completed[:before]
                w.reports.pop(stage,None)
            w.status, w.error = 'error', str(exc)
            w.log.emit('workflow_error', 'main_agent', stage=stage, error=str(exc))
            w.save()
            raise
        finally:
            self.allowed_stage = None

    def plan(self, text):
        # Kullanıcı cümlesini çalıştırmadan önce yapılandırılmış bir plana çevirir.
        # Örnek: 'Eşiği 0.3 yap' -> {'threshold': 0.3}. Plan ayrıca kullanıcıya onaylatılır.
        w = self.workflow
        prompt = ('Convert the user request to JSON ONLY. This application compares Logistic Regression, Decision Tree, '
                  'and Random Forest on UCI online shopping sessions. Supported keys: threshold (0 to 1), '
                  'fraction (0 to 1), tree_depth (1 to 40), forest_trees (10 to 500), '
                  'outlier_quantile (0.5 to 1), remove_outliers (boolean), summary (short Turkish sentence). '
                  'Include only changes the user requested; do not invent settings. '
                  'If the user requests a different dataset or algorithm family, put an explanation in unsupported. '
                  'The request can be Turkish. A request to rerun the last two agents preserves the data preparation. '
                  'Never execute a request; produce a plan for user approval. Current settings: '+
                  json.dumps(w.settings.to_dict())+'\nUser request: '+text)
        response = self.llm_factory(w.settings, w.log, 'main_agent').call(prompt)
        match = re.search(r'\{.*\}', response, re.S)
        if not match: raise ValueError('Model did not return a valid plan. Try a clearer request.')
        parsed = json.loads(match.group())
        if parsed.get('unsupported'): raise ValueError(parsed['unsupported'])
        allowed = {'threshold','fraction','tree_depth','forest_trees','outlier_quantile','remove_outliers'}
        # Yalnızca desteklenen ayarlar kabul edilir. LLM, plan yanıtıyla keyfi
        # bir dosya yolu veya yeni algoritma çalıştıramaz.
        changes = {k:v for k,v in parsed.items() if k in allowed}
        if 'fraction' in changes and 1 < float(changes['fraction']) <= 100:
            # Model yüzde 10'u 10 olarak yazmışsa, kullanılan oran biçimi olan 0.10'a çevir.
            changes['fraction'] = float(changes['fraction'])/100
        candidate = Settings(**(w.settings.to_dict() | changes)).validate()
        w.log.emit('user_request', 'main_agent', request=text, plan=parsed)
        return candidate, parsed.get('summary', 'Altı aşamalı iş akışı çalıştırılacak.')

def write_summary(workflow):
    # Bütün ajanlar bittiğinde çağrı istatistiklerini ve grafiklerini üretir.
    # Bunlar yeni sayı uydurmaz; kayıtlı olayları ve hesaplanmış metrikleri kullanır.
    from .storage import write_json
    summary = workflow.log.llm_summary()
    write_json(workflow.folder/'llm_summary.json', summary)
    from .plots import workflow_plots
    workflow_plots(workflow)
