"""Run: python -m streamlit run app.py"""
# SUNUMDA BAŞLANGIÇ NOKTASI: Üç ekranı bu dosya kurar.
# Veri seti -> kullanıcı veriyi tanır; İş akışı -> ana ajanla konuşur;
# Sonuçlar -> üç modelin ölçümlerini karşılaştırır.
# Veri hesapları shopflow klasöründeki modüllere bırakılır; burada ekran ve olaylar yönetilir.
import io
import json
import threading
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

from shopflow.config import ROOT, DATA_PATH, SOURCE_URL, STAGES, TITLES, Settings
from shopflow.data import load_data
from shopflow.workflow import Workflow

# Sayfa başlığı ve CSS sadece görünümü düzenler; bilimsel ölçümlerin hesabı aşağıdaki
# tablo/grafik komutlarında yapılmaz, hesaplanmış değerler bu bileşenlere verilir.
st.set_page_config(page_title='ShopFlow | Purchase intent lab', page_icon='◈', layout='wide')
st.markdown('''<style>
.stApp {background: #0c1120;}
.block-container {max-width: 1440px; padding-top: 4rem;}
h1,h2,h3 {letter-spacing:-.035em;}
[data-testid="stMetric"] {background:#151e32;border:1px solid #27344b;border-radius:16px;padding:18px;}
[data-testid="stSidebar"] {background:#10182a;}
.kicker {color:#8e9bff;font-weight:700;letter-spacing:.18em;font-size:12px;}
.hero {color:#a4b2ca;max-width:850px;font-size:17px;line-height:1.65;}
.stage {padding:12px 14px;border:1px solid #29354d;border-radius:12px;margin-bottom:8px;background:#131c2e;}
.muted {color:#96a5be;font-size:13px;}
</style>''', unsafe_allow_html=True)

if 'workflow' not in st.session_state:
    # Streamlit, her buton/alan değişiminde dosyayı yeniden çalıştırabilir.
    # session_state sayesinde o kullanıcıya ait çalışma, ajanlar ve bekleyen onay korunur.
    st.session_state.workflow = None
    st.session_state.controller = None
    st.session_state.worker = None
    st.session_state.pending_plan = None
    st.session_state.selected_data = str(DATA_PATH)
    st.session_state.worker_notice = None
    st.session_state.chat_history = []

def busy():
    # Arka plandaki hesap hâlâ sürüyorsa ayar değiştirme gibi çakışabilecek işleri kapatırız.
    return st.session_state.worker is not None and st.session_state.worker.is_alive()

def zip_outputs(folder):
    # Sonuçları diske yeni bir ZIP yazmadan, bellekte paketleyip indirme düğmesine verir.
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in Path(folder).rglob('*'):
            if path.is_file() and path.suffix in ['.csv','.json','.jsonl','.png','.md']:
                archive.write(path, path.relative_to(folder))
    return buffer.getvalue()

def start_worker():
    # Uzun LLM/eğitim işini ayrı bir thread'de yürütürüz; böylece arayüz ilerlemeyi
    # gösterebilir. Arka plan thread'i Streamlit bileşeni çizmez, Workflow'u günceller.
    w, controller = st.session_state.workflow, st.session_state.controller
    def work():
        try:
            while w.next_stage:
                # Kullanıcının aykırı kayıt kararına gelince döngüyü durdururuz.
                # Kullanıcı düğmeye basınca aynı çalışma kaldığı yerden devam eder.
                if w.next_stage == 'algorithms' and w.outlier_decision is None:
                    w.status = 'awaiting_outlier_approval'
                    w.save()
                    break
                # Her step çağrısı ana ajan üzerinden yalnızca bir görev ajanını yürütür.
                controller.step()
        except Exception as exc:
            w.status, w.error = 'error', str(exc)
            w.save()
    worker = threading.Thread(target=work, daemon=True, name='shopflow-workflow')
    st.session_state.worker = worker
    st.session_state.worker_notice = None
    worker.start()

with st.sidebar:
    # Sol menü ekranı ve LLM bağlantısını seçer. 'qwen2.5:3b' ajanların dil modelidir;
    # sonuçlarda karşılaştırılan üç sınıflandırıcı ayrı modellerdir.
    st.markdown('### ◈ ShopFlow')
    st.caption('MULTI-AGENT PURCHASE INTENT LAB')
    page = st.radio('Çalışma alanı', ['Veri seti', 'İş akışı', 'Sonuçlar'], label_visibility='collapsed')
    st.divider()
    st.caption('YEREL DİL MODELİ')
    model_name = st.text_input('Ollama modeli', 'qwen2.5:3b', disabled=busy())
    backend = st.selectbox('Sağlayıcı', ['ollama', 'openai_compatible'], disabled=busy())
    llm_url = st.text_input('Model adresi', 'http://127.0.0.1:11434' if backend=='ollama'
                           else 'http://127.0.0.1:1234/v1', disabled=busy())
    st.caption('Veri yerel araçlarla işlenir. Modele yalnızca dosya yolları ve özet raporlar gider.')
    st.divider()
    st.markdown('**BLM3120 · Fall 2026**')
    st.caption('Ahmet Yıldırım · 23011071\n\nEnes Çetin · 22011042')

st.markdown('<div class="kicker">WEB MINING / SUPERVISED LEARNING</div>', unsafe_allow_html=True)

if page == 'Veri seti':
    # EKRAN 1: Verinin boyutu, hedef dengesi, kategoriler ve örnek kayıtlar.
    # Buradaki filtreler tabloyu keşfetmek içindir; eğitim akışı seçili CSV'yi
    # kendi veri filtreleme ajanıyla hazırlayacaktır.
    st.title('Bir oturum. Satın alma ihtimali.')
    st.markdown('<p class="hero">Ziyaret davranışlarından satın alma niyetini inceleyin. Aynı veri, aynı test kümesi, üç farklı sınıflandırıcı.</p>', unsafe_allow_html=True)
    path = Path(st.session_state.selected_data)
    if not path.exists():
        st.warning('Veri dosyası henüz yok. KURULUM.cmd dosyasını çalıştırın.')
        st.stop()
    try:
        df, summary = load_data(path)
    except Exception as exc:
        st.error(str(exc)); st.stop()
    cols = st.columns(4)
    # Revenue 0/1 olduğu için toplamı satın alma sayısını, ortalaması oranını verir.
    for col, label, value in zip(cols, ['Oturum','Özellik','Satın alma','Satın alma oranı'],
                                 [f'{len(df):,}',len(df.columns)-1, f'{int(df.Revenue.sum()):,}',f'{df.Revenue.mean():.1%}']):
        col.metric(label, value)
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader('Hedef dağılımı')
        counts = df.Revenue.map({0:'Satın alma yok',1:'Satın alma var'}).value_counts()
        st.bar_chart(counts, color='#8588ff', height=240)
    with right:
        st.subheader('Ziyaretlerin dağılımı')
        feature = st.selectbox('İncelenecek özellik', ['Month','VisitorType','Browser','OperatingSystems','TrafficType'])
        st.bar_chart(df[feature].astype(str).value_counts().head(12), color='#26c4b1', height=240)
    st.subheader('Veriyi keşfet')
    a,b,c = st.columns(3)
    target = a.selectbox('Satın alma sonucu', ['Tümü','Var','Yok'])
    month = b.selectbox('Ay', ['Tümü']+sorted(df.Month.dropna().unique().tolist()))
    limit = c.slider('Gösterilecek kayıt',10,200,30)
    selected = df
    if target != 'Tümü': selected = selected[selected.Revenue == int(target=='Var')]
    if month != 'Tümü': selected = selected[selected.Month == month]
    st.caption(f'{len(selected):,} eşleşen kayıt · tablo ilk {limit} kaydı gösterir')
    st.dataframe(selected.head(limit), width='stretch', height=280)
    with st.expander('Özet istatistikler ve veri kalitesi'):
        st.dataframe(df.describe(include='all').T, width='stretch')
        st.json(summary)
    with st.expander('Aynı şemada başka bir CSV yükle'):
        # Yüklenen dosyanın adı içerik özetinden oluşturulur. Ardından aynı zorunlu
        # sütun şemasına uyup uymadığı load_data ile kontrol edilir.
        uploaded = st.file_uploader('UCI ile aynı 18 sütunu içeren CSV',type='csv',disabled=busy())
        if uploaded and st.button('Dosyayı seç',disabled=busy()):
            if uploaded.size > 20*1024*1024:
                st.error('Dosya en fazla 20 MB olabilir.')
            else:
                import hashlib
                uploaded_path = ROOT/'data'/('uploaded_'+hashlib.sha256(uploaded.getvalue()).hexdigest()[:12]+'.csv')
                uploaded_path.write_bytes(uploaded.getvalue())
                try:
                    load_data(uploaded_path)
                    st.session_state.selected_data = str(uploaded_path)
                    st.rerun()
                except Exception as exc: st.error(str(exc))
    st.caption('Kaynak: UCI · Sakar & Kastro (2018) · CC BY 4.0 · DOI: 10.24432/C5F88Q')
    st.link_button('UCI veri kaynağı',SOURCE_URL)

elif page == 'İş akışı':
    # EKRAN 2: Kullanıcı sadece ana ajanla iletişim kurar.
    # Önce doğal dil -> plan; ardından onay -> gerçek çalışma yapılır.
    st.title('Hedefi yaz. Ajanlar çalışsın.')
    st.markdown('<p class="hero">Ana ajan planı sunar, altı görev ajanını sırayla çalıştırır ve raporlarını kontrol eder. Her adımı buradan izleyebilirsiniz.</p>', unsafe_allow_html=True)
    w = st.session_state.workflow
    example = 'Logistic Regression, Decision Tree ve Random Forest modellerini karşılaştır. Eğitim verisinin tamamını kullan, karar eşiği 0.5 olsun.'
    request = st.text_area('Ana ajana isteğin',value=example,height=95,disabled=busy(),
                           placeholder='Örnek: Eşiği 0.3 yap, son iki ajanı yeniden çalıştır.')
    if st.button('Planı hazırla',type='primary',disabled=busy()):
        try:
            from shopflow.agents import Orchestrator
            with st.spinner('Ana ajan isteği değerlendiriyor…'):
                if w is None or w.settings.data_path != st.session_state.selected_data:
                    # İlk istek yeni bir çalışma ve ona bağlı yedi ajanı oluşturur.
                    # Veri ekranından başka CSV seçilmişse eski veriye ait çalışma
                    # kullanılmaz; plan artık seçili dosyanın yoluyla hazırlanır.
                    w = Workflow(Settings(data_path=st.session_state.selected_data,model=model_name,
                                          llm_url=llm_url,llm_backend=backend))
                    st.session_state.workflow = w
                    st.session_state.controller = Orchestrator(w)
                elif w.settings.model != model_name or w.settings.llm_url != llm_url or w.settings.llm_backend != backend:
                    w.settings.model,w.settings.llm_url,w.settings.llm_backend=model_name,llm_url,backend
                    st.session_state.controller=Orchestrator(w)
                # Bu çağrı yalnızca plan çıkarır. Henüz veriyi işleyen ajan döngüsü başlamaz.
                settings, summary = st.session_state.controller.plan(request)
                st.session_state.pending_plan = (settings,summary,request)
                st.session_state.chat_history.append(('user',request))
                st.session_state.chat_history.append(('assistant',summary))
        except Exception as exc:
            st.error('Plan oluşturulamadı: '+str(exc))
            st.info('Ollama uygulamasının açık olduğunu kontrol edin. Yerel model: qwen2.5:3b. Ayrıntı events.jsonl dosyasına yazılır.')
    if st.session_state.pending_plan:
        # Planı ve değişecek parametreleri kullanıcı görebilir; onay düğmesi
        # basılmadan start_worker çağrılmaz.
        settings,summary,original = st.session_state.pending_plan
        st.info(summary)
        st.markdown('**Plan:** Dönüştür → Filtrele ve ayır → Özellik çıkar → Aykırı değer tespit et → 3 modeli çalıştır → Değerlendir')
        st.json({k:v for k,v in settings.to_dict().items() if k in
                 ['fraction','threshold','outlier_quantile','tree_depth','forest_trees','remove_outliers']},expanded=False)
        a,b=st.columns([1,4])
        if a.button('Onayla ve başlat',disabled=busy()):
            from shopflow.agents import Orchestrator
            old = w.settings
            if w.completed:
                # Veri hazırlığını etkileyen ayar değişmişse yeni çalışma gerekir.
                # Sadece eşik/algoritma ayarları değiştiyse önceki ayrım korunabilir.
                prep_changed = settings.fraction != old.fraction or settings.outlier_quantile != old.outlier_quantile or settings.data_path != old.data_path
                if prep_changed:
                    w = Workflow(settings)
                    st.session_state.workflow = w
                else:
                    # Hocanın 'son iki ajanı yeniden çalıştır' örneğinin arayüz bağlantısı.
                    w.rerun(threshold=settings.threshold,tree_depth=settings.tree_depth)
                    # A changed exclusion policy always requires a fresh explicit decision below.
                    if settings.remove_outliers != old.remove_outliers:
                        w.outlier_decision = None
                w.settings = settings
            else: w.settings = settings
            st.session_state.controller = Orchestrator(w)
            w.approve_plan()
            st.session_state.pending_plan = None
            start_worker()
            st.rerun()
        if b.button('Planı iptal et',disabled=busy()):
            st.session_state.pending_plan = None
            st.rerun()
    if w is not None and w.status == 'awaiting_outlier_approval' and not busy():
        # Tespit edilen kayıt sayısını ve süre sınırını araç raporundan gösteririz.
        # Kullanıcı çıkarma seçerse yalnızca eğitim kopyasında uygulanır.
        report = w.reports['outliers']
        st.warning(f"{report['outliers_found']} eğitim oturumu aykırı olarak işaretlendi. Toplam süre sınırı: {report['duration_cutoff_seconds']:,.1f} saniye. Bu tespit otomatik olarak kayıt silmez.")
        st.caption('Çıkarma yalnızca bu çalışmanın eğitim kopyasına uygulanır. Ham CSV ve test kümesi korunur.')
        a,b=st.columns(2)
        if a.button('Eğitim kopyasından çıkar',type='primary'):
            w.decide_outliers(True); start_worker(); st.rerun()
        if b.button('Kayıtları koru ve devam et'):
            w.decide_outliers(False); start_worker(); st.rerun()
    @st.fragment(run_every='1s')
    def monitor():
        # Fragment, bütün sayfayı baştan çizmeden saniyede bir bu bölümü yeniler.
        # Günlüklerden gerçek başlangıç/rapor mesajları ve LLM çağrı özetleri okunur.
        current = st.session_state.workflow
        if current is None:
            st.caption('Bir görev yazarak ilk çalışmayı başlatın.'); return
        st.divider()
        st.subheader('Ajan monitörü')
        st.progress(len(current.completed)/6,text=f'{len(current.completed)}/6 aşama tamamlandı · {current.status}')
        columns=st.columns(3)
        for i,(stage,title) in enumerate(zip(STAGES,TITLES)):
            is_running = current.status.endswith(':'+stage)
            badge = '✓' if stage in current.completed else '●' if is_running else '○'
            seconds=current.reports.get(stage,{}).get('agent_seconds')
            detail = f'{seconds:.2f} s' if seconds is not None else 'Çalışıyor' if is_running else 'Bekliyor'
            columns[i%3].markdown(f'<div class="stage">{badge} <b>{i+1}. {title}</b><br><span class="muted">{detail}</span></div>',unsafe_allow_html=True)
        if current.error: st.error(current.error)
        events=current.log.read()
        # Sayısal sonuçlar doğrulanmış araç raporundan alınır. Ham model anlatımı,
        # günlükte inceleme amacıyla saklanır; sonuç tablosunun veri kaynağı araçlardır.
        messages=[e for e in events if e['kind'] in ['agent_start','agent_report','main_report_review','tool_error','workflow_error']]
        with st.expander(f'Ajan mesajları ve raporlar ({len(messages)})',expanded=True):
            for e in messages[-14:]:
                if e['kind']=='agent_start': st.markdown(f"**Ana ajan → {e['target']}:** {e.get('instruction','Başla')}")
                elif e['kind']=='agent_report':
                    st.markdown(f"**{e['agent']} → Ana ajan:** Görev tamamlandı.")
                    st.json(e['report'],expanded=False)
                elif e['kind']=='main_report_review': st.caption('Ana ajan kontrolü: '+e.get('stage','')+' görevinden araç raporu alındı. Ölçümler yukarıdaki doğrulanmış rapordadır.')
                else: st.error(e.get('error',''))
        calls=current.log.llm_summary()
        if calls: st.dataframe(pd.DataFrame(calls).T.rename_axis('agent'),width='stretch')
        worker=st.session_state.worker
        notice=(str(current.folder),current.status,len(current.completed))
        # Thread bitince ana sayfayı bir kez yenileriz; örneğin onay düğmeleri görünür.
        # notice kaydı, aynı bitiş için sonsuz yenileme döngüsü oluşmasını önler.
        if worker is not None and not worker.is_alive() and st.session_state.worker_notice != notice:
            st.session_state.worker_notice=notice
            st.rerun()
    monitor()
    saved_root=ROOT/'artifacts'/'live_verification'
    # Önceki gerçek çalışmaları sunumda açıp incelemek için kayıtlı durum/günlük okunur.
    # Bunlar geçmiş çalışmalardır; canlı çalışmanın zaman bilgisi olarak sunulmaz.
    saved_states=sorted(saved_root.glob('size_*/state.json')) if saved_root.exists() else []
    if saved_states:
        with st.expander('Kaydedilmiş gerçek ajan çalışmaları',expanded=w is None):
            selected_run=st.selectbox('Çalışma kaydı',saved_states,index=len(saved_states)-1,
                                      format_func=lambda p:p.parent.name)
            recorded=json.loads(selected_run.read_text(encoding='utf-8'))
            st.progress(len(recorded['completed'])/6,text=f"{len(recorded['completed'])}/6 · {recorded['status']}")
            from shopflow.storage import EventLog
            recorded_log=EventLog(selected_run.parent)
            st.dataframe(pd.DataFrame(recorded_log.llm_summary()).T.rename_axis('agent'),width='stretch')
            for event in recorded_log.read():
                if event['kind']=='agent_report':
                    st.markdown('**'+event['agent']+' → Ana ajan**')
                    st.json(event['report'],expanded=False)
    if w is not None and w.status=='finished':
        st.success('Altı görev tamamlandı. Sonuçlar ekranından karşılaştırmaları inceleyebilirsiniz.')
        st.download_button('Sonuçları, grafikleri ve günlükleri indir',zip_outputs(w.folder),file_name='shopflow_run.zip')
    if w is not None and w.status=='error' and not busy():
        if st.button('Başarısız aşamayı yeniden dene'):
            w.error=None
            start_worker(); st.rerun()

else:
    # EKRAN 3: Güncel ajan çalışması veya önceden ölçülmüş kontrollü deneyler.
    st.title('Aynı test. Üç farklı yaklaşım.')
    st.markdown('<p class="hero">Satın alma sınıfındaki başarıyı, hesaplama maliyetini ve parametre duyarlılığını birlikte değerlendirin.</p>',unsafe_allow_html=True)
    w = st.session_state.workflow
    benchmark_path=ROOT/'artifacts'/'benchmark'/'metrics.csv'
    choices=[]
    # Önceki turun sonuçları bellekte kalsa da yeni tur tamamlanmadan güncel
    # sonuç diye gösterilmez. Ana ajanın rapor incelemesi de bitmiş olmalıdır.
    if w is not None and w.status == 'finished' and not busy() and w.results:
        choices.append('Bu ajan çalışması')
    if benchmark_path.exists(): choices.append('Kontrollü deneyler')
    if not choices:
        st.info('Önce iş akışını tamamlayın veya python scripts/run_experiments.py komutunu çalıştırın.'); st.stop()
    source=st.selectbox('Sonuç kaynağı',choices)
    is_benchmark=source=='Kontrollü deneyler'
    if is_benchmark:
        # Kaydedilmiş 54 ölçüm satırından istenen veri oranı/eşik/aykırı değer
        # koşulu seçilir. Kaydırıcı burada mevcut sonuçları filtreler.
        all_results=pd.read_csv(benchmark_path)
        a,b,c=st.columns(3)
        fraction=a.select_slider('Eğitim verisi oranı',options=[.1,.5,1.],value=1.,format_func=lambda x:f'{x:.0%}')
        threshold=b.select_slider('Karar eşiği',options=[.3,.5,.7],value=.5)
        remove=c.toggle('Süre aykırılarını çıkar',value=False)
        frame=all_results[(all_results.fraction==fraction)&(all_results.threshold==threshold)&(all_results.remove_outliers==remove)]
        folder=benchmark_path.parent
        st.caption('Bu panel ölçülmüş hesaplama deneylerini gösterir. LLM/ajan süreleri ayrı ajan günlüklerinde tutulur.')
    else:
        # Bu oturumdaki ajan çalışması bittiğinde hesaplanmış üç satır kullanılır.
        frame=pd.DataFrame(w.results); folder=w.folder
    cards=st.columns(3)
    for card,(_,row) in zip(cards,frame.iterrows()):
        card.metric(row.algorithm,f'{row.f1:.3f}',delta=f'F1 · recall {row.recall:.3f}',delta_color='off')
    left,right=st.columns(2)
    with left:
        st.subheader('Satın alma sınıfı başarısı')
        st.bar_chart(frame.set_index('algorithm')[['precision','recall','f1']],color=['#8588ff','#26c4b1','#ffc163'],height=290,stack=False)
    with right:
        st.subheader('Çalışma süresi')
        st.bar_chart(frame.set_index('algorithm')[['fit_seconds','predict_seconds']],color=['#8588ff','#26c4b1'],height=290)
    st.subheader('Karşılaştırma tablosu')
    columns=['algorithm','train_rows','test_rows','accuracy','precision','recall','f1','f1_ci_low','f1_ci_high','roc_auc','average_precision','runtime_seconds','rss_peak_mb','rss_delta_mb','python_peak_mb']
    # Aynı üç algoritmanın kalite, süre ve bellek değerlerini yan yana gösteririz.
    st.dataframe(frame[columns],width='stretch',hide_index=True)
    st.caption('Pozitif sınıf: satın alma. RSS, süreç taban belleğini içerir; artış ayrıca verilir. 10 ms örnekleme çok kısa bellek sıçramalarını kaçırabilir. F1 aralığı: sabit model tahminleri üzerinde 1.000 bootstrap örneği.')
    with st.expander('Karışıklık matrisleri',expanded=True):
        cols=st.columns(3)
        for col,(_,row) in zip(cols,frame.iterrows()):
            col.markdown('**'+row.algorithm+'**')
            col.dataframe(pd.DataFrame([[int(row.tn),int(row.fp)],[int(row.fn),int(row.tp)]],
                index=['Gerçek: yok','Gerçek: var'],columns=['Tahmin: yok','Tahmin: var']),width='stretch')
    with st.expander('Örnek tahminler ve istatistiksel karşılaştırma'):
        prediction=folder/(f'predictions_{fraction:.1f}_{int(remove)}.csv' if is_benchmark else 'predictions.csv')
        if prediction.exists(): st.dataframe(pd.read_csv(prediction).head(25),width='stretch',hide_index=True)
        significance=folder/'significance.csv'
        # Kontrollü deney dosyasındaki McNemar testleri 0.5 eşik için hesaplanmıştır.
        # Canlı çalışmanın dosyası ise o çalışmanın kendi eşiğini kullanır.
        if significance.exists():
            sig=pd.read_csv(significance)
            if is_benchmark: sig=sig[(sig.fraction==fraction)&(sig.remove_outliers==remove)]
            st.dataframe(sig,width='stretch',hide_index=True)
            st.caption('Exact McNemar: eşleştirilmiş doğru/yanlış tahminler; üç karşılaştırmaya Holm düzeltmesi. F1 farkını doğrudan test etmez. Deney panelindeki testler 0.5 eşiğindedir.')
    if is_benchmark:
        for name in ['scalability.png','sensitivity.png']:
            path=folder/'plots'/name
            if path.exists(): st.image(str(path),width='stretch')
    st.download_button('Ölçümleri CSV indir',frame.to_csv(index=False).encode('utf-8'),file_name='comparison.csv')
    st.download_button('Tüm sonuçları ve grafikleri indir',zip_outputs(folder),file_name='shopflow_results.zip')
    final_report=ROOT/'report'/'Final_Report.pdf'
    if final_report.exists(): st.download_button('Proje raporu (PDF)',final_report.read_bytes(),file_name='Final_Report.pdf')
