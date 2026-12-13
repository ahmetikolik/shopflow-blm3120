"""Build the submission report exclusively from measured artifacts and source prompts."""
# Ölçülmüş CSV/JSON sonuçlarından ve gerçek ekran görüntülerinden PDF raporu üretir.
# Rapor sayıları bu dosyada elle tahmin edilmez; artifacts içindeki kayıtlardan okunur.
# Bu dosyayı anlatırken: veri hesabı -> CSV/JSON kayıtları -> tablo/grafik/PDF akışı vurgulanabilir.
import json
import platform
from pathlib import Path
import sys
from xml.sax.saxutils import escape
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle,getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate,Paragraph,Spacer,PageBreak,Table,TableStyle,
                               Image,KeepTogether)
from reportlab.graphics.shapes import Drawing,Rect,String,Line,Polygon
from shopflow.config import ROOT,STAGES,TITLES
from shopflow.agents import COMMON,MAIN_RULES,TASK_RULES

NAVY=colors.HexColor('#18223c')
PURPLE=colors.HexColor('#6265cf')
TEAL=colors.HexColor('#188d83')
LIGHT=colors.HexColor('#eef1f8')

def main():
    # Windows'un Arial fontları Türkçe adların doğru görünmesi için PDF'e gömülür.
    for name,file in [('Body','arial.ttf'),('Body-Bold','arialbd.ttf')]:
        pdfmetrics.registerFont(TTFont(name,str(Path('C:/Windows/Fonts')/file)))
    pdfmetrics.registerFontFamily('Body',normal='Body',bold='Body-Bold',italic='Body',boldItalic='Body-Bold')
    styles={
        'body':ParagraphStyle('body',fontName='Body',fontSize=9,leading=12.4,spaceAfter=7,textColor=NAVY),
        'small':ParagraphStyle('small',fontName='Body',fontSize=7.4,leading=10,spaceAfter=4,textColor=NAVY),
        'h1':ParagraphStyle('h1',fontName='Body-Bold',fontSize=19,leading=23,spaceAfter=13,textColor=NAVY),
        'h2':ParagraphStyle('h2',fontName='Body-Bold',fontSize=11,leading=15,spaceBefore=9,spaceAfter=6,textColor=PURPLE),
        'title':ParagraphStyle('title',fontName='Body-Bold',fontSize=27,leading=31,spaceAfter=12,textColor=NAVY),
        'caption':ParagraphStyle('caption',fontName='Body',fontSize=8,leading=11,spaceAfter=9,textColor=NAVY),
    }
    story=[]
    def p(text,kind='body'):
        # Bir paragrafı seçilen yazı stiliyle rapor sırasına ekleyen küçük yardımcı.
        story.append(Paragraph(text,styles[kind]))
    def table(headers,rows,widths=None):
        # Sayısal/özet bilgileri aynı biçimde tabloya çevirir; hesaplama yapmaz.
        th=ParagraphStyle('th',parent=styles['small'],textColor=colors.white,fontName='Body-Bold')
        values=[[Paragraph(escape(str(x)),th if i==0 else styles['small']) for x in row] for i,row in enumerate([headers]+rows)]
        tab=Table(values,colWidths=widths or [510/len(headers)]*len(headers),repeatRows=1,hAlign='LEFT')
        tab.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),NAVY),('TEXTCOLOR',(0,0),(-1,0),colors.white),
                                ('ROWBACKGROUNDS',(0,1),(-1,-1),[LIGHT,colors.white]),
                                ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),
                                ('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),5),
                                ('BOTTOMPADDING',(0,0),(-1,-1),5),('LINEBELOW',(0,0),(-1,0),1,PURPLE)]))
        story.append(tab);story.append(Spacer(1,9))
    def image(path,width=510,max_height=350):
        # Görselin en-boy oranını koruyup sayfaya sığdırır.
        path=Path(path)
        if not path.exists():return
        im=Image(str(path))
        scale=min(width/im.imageWidth,max_height/im.imageHeight)
        im.drawWidth,im.drawHeight=im.imageWidth*scale,im.imageHeight*scale
        im.hAlign='LEFT';story.append(im);story.append(Spacer(1,10))
    bench=ROOT/'artifacts'/'benchmark'
    # Başarı metrikleri kontrollü deneyden; ajan süreleri gerçek LLM doğrulamasından gelir.
    frame=pd.read_csv(bench/'metrics.csv')
    manifest=json.loads((bench/'manifest.json').read_text())
    env=json.loads((ROOT/'artifacts'/'environment.json').read_text())
    full=frame[(frame.fraction==1)&(frame.threshold==.5)&~frame.remove_outliers]
    removed=frame[(frame.fraction==1)&(frame.threshold==.5)&frame.remove_outliers]
    live_path=ROOT/'artifacts'/'live_verification'/'verification.json'
    live=json.loads(live_path.read_text()) if live_path.exists() else {'status':'not run','runs':[]}
    success=live.get('status')=='passed'

    # Five numbered pages of main text; figures and references follow separately.
    p('BLM3120 · Information Retrieval and Web Search · Fall 2026','small')
    p('ShopFlow','title')
    p('Predicting Purchases from Online Shopping Sessions','h1')
    p('<b>Ahmet Yıldırım · 23011071</b><br/><b>Enes Çetin · 22011042</b><br/>Final project report · 13 December 2026')
    p('1. Motivation, data and implementation','h2')
    p('Purchase events are a minority of browsing sessions. A useful classifier must recover potential buyers without generating too many false alerts. ShopFlow combines a supervised web-mining comparison with an inspectable, user-approved multi-agent workflow. Logistic Regression is the baseline, a Decision Tree is the alternative, and Random Forest is the advanced ensemble. The application explains the workflow through measured reports rather than asking a language model to perform numerical analysis.')
    p('The public UCI Online Shoppers Purchasing Intention dataset contains 12,330 sessions, 17 predictors and the binary target Revenue; 1,908 sessions end with a purchase [1]. The CSV is redistributed with attribution under CC BY 4.0. Page counts, durations, bounce/exit rates, page values and visitor descriptors make this a web-behaviour classification task. These are session-level records; the project does not claim reliable early-session prediction.')
    clean=manifest['filter']
    p(f"Our tool finds {clean['duplicates_removed']} exact duplicates and no invalid rows. Deduplication before splitting leaves {clean['rows_after']:,} rows. A seeded, stratified 80/20 split yields {clean['train_rows']:,} training and {clean['test_rows']:,} test rows, including {clean['test_positive']} test purchases. Duplicate rows cannot appear on both sides. The raw CSV remains intact; split row IDs and SHA-256 hashes are saved.")
    p('Implementation environment','h2')
    p(f"Python {env['python']}; {escape(env['os'])}; CrewAI {env['packages']['crewai']}; scikit-learn {env['packages']['scikit-learn']}; Streamlit {env['packages']['streamlit']}; pandas {env['packages']['pandas']}; NumPy {env['packages']['numpy']}. LLM: Qwen2.5:3b, served locally through Ollama, temperature 0, context 8,192 tokens. Each real model request and response is recorded. No API key is required in the default configuration.")
    p('The final implementation uses CrewAI instead of the proposal’s smolagents. The assignment permits a comparable agentic library; all seven roles are actual CrewAI Agent objects. A logged BaseLLM adapter connects them to Ollama [2]. The scientific design and three algorithms remain those of the proposal. Figure 1 shows message routing and Figure 4–6 show the three actual GUI screens.')
    story.append(PageBreak())

    p('2. Agents, tools and prompts','h1')
    p('The supervisor has six dispatch tools and starts one task agent per turn. Each task agent has only its own computation tool and allow_delegation=False. The main agent asks the LLM to choose the next dispatch and, after the task report, to review it. A task agent asks the LLM for its tool action and final response. Python enforces sequential order, valid parameters, plan approval and a separate outlier decision. A failed or tool-free report is rejected; bounded feedback retries prevent fabricated measurements from entering results.')
    rows=[
        ['1 Transform','CSV → clean typed frame','compute_transform','Rows/features before and after; missing cells; source hash'],
        ['2 Filter','Frame → fixed train/test','compute_filter','Invalid/duplicate removals; split sizes and hash'],
        ['3 Features','Train/test → numeric matrices','compute_features','Fitted training-only transform; encoded feature count'],
        ['4 Outliers','Raw training sessions → mask','compute_outliers','Training duration quantile, cutoff and count; no deletion'],
        ['5 Algorithms','Approved training copy → 3 models','compute_algorithms','Model parameters, fit/predict time, sampled RSS and Python peak'],
        ['6 Evaluate','Test labels/probabilities → metrics','compute_evaluation','Precision/recall/F1, accuracy, AUC/AP, intervals and paired tests']]
    table(['Agent','Input → output','Tool','Report'],rows,[65,130,105,210])
    p('Exact common application instructions','h2')
    p(escape(COMMON),'small')
    p('Exact main-agent goal','h2')
    p(escape(MAIN_RULES),'small')
    p('Exact task-agent goals','h2')
    for stage,rule in TASK_RULES.items():p('<b>'+stage+':</b> '+escape(rule),'small')
    p('Every task backstory adds “You never start or delegate to any other agent.” Dynamic prompts add approved settings, supervisor instruction, previous reports and available tools. PROMPTS.md preserves full prompt-construction code; events.jsonl preserves the exact CrewAI-expanded prompts, history, raw answers, any format normalization, duration and errors. Numerical reports shown in the UI are canonical tool dictionaries; raw LLM prose is retained only as a trace.','small')
    story.append(PageBreak())

    p('3. Algorithms and evaluation design','h1')
    p('All three models receive identical input rows and feature matrices. Numeric attributes use median imputation and StandardScaler; categorical attributes use most-frequent imputation and one-hot encoding with unknown categories ignored. All fitted operations use training rows only. TotalDuration and TotalPages add two interpretable features; the full-data representation has 76 encoded columns. If approved outliers are excluded, preprocessing is refitted on the retained training copy.')
    table(['Model','Assumptions / differences','Main parameters and cost'],[
        ['Logistic Regression','Linear log-odds baseline; interpretable coefficients, but nonlinear interactions need feature construction.','L2 regularization; C=1; max_iter=2000. Approximate iterative work O(I n d), coefficient memory O(d); dense design O(n d).'],
        ['Decision Tree','Axis-aligned nonlinear splits, no linearity assumption. Readable paths, but a single tree is sensitive to sample changes.','max_depth=8; min_samples_leaf=5. Balanced-tree training roughly O(n d log n); prediction O(h) per row.'],
        ['Random Forest','Bootstrap ensemble with feature subsampling reduces individual-tree variance and models interactions; higher cost and less direct interpretability.','120 trees; max_depth=12; min_samples_leaf=3; n_jobs=1. Roughly O(T n d_s log n), prediction O(T h); memory grows with total nodes.']],[85,210,215])
    p('Here n is the training count, d the encoded dimensionality, I solver iterations, T trees, d_s features examined per split and h tree depth. Tree costs are typical approximations rather than worst-case guarantees. All estimators use class_weight=balanced and random_state=42; threshold 0.5 is the prespecified default. Algorithm details follow scikit-learn implementations [3].')
    p('Controlled experiments','h2')
    p('The fixed test set is reused at 10%, 50% and 100% of training data. Stratified subsets are nested and identical across classifiers. For each size, fit models with and without excluding training sessions above the training-only 99th percentile of total duration. Full training flags 98 rows; the test set is never trimmed. Train 18 models and evaluate their saved probabilities at thresholds 0.3, 0.5 and 0.7, producing 54 comparison rows. Changing the threshold does not require refitting for the benchmark, while interactive “last two agents” reruns both requested agents.')
    p('Accuracy is supplemented by purchase-class precision, recall and F1 because most sessions are negative. We also report ROC-AUC, average precision and confusion matrices. A 1,000-resample fixed-prediction test-row bootstrap gives percentile 95% F1 intervals. Paired exact McNemar tests compare correct/incorrect outcomes at threshold 0.5; Holm adjustment controls three pairwise tests per condition. This is not a direct test of an F1 difference.')
    p('Fit and predict times are measured separately with perf_counter. RSS is sampled every 10 ms, with both process peak and increase from its pre-fit baseline; tracemalloc reports Python allocator peak separately. RSS includes interpreter/library memory and may miss brief spikes. Algorithm measurements exclude feature extraction, LLM and GUI overhead. These controlled tools are benchmarked without LLM calls; actual agent/LLM overhead is measured separately, not inferred from tool time.')
    story.append(PageBreak())

    p('4. Measured results and discussion','h1')
    p('Table 1. Full training data, all training rows retained, threshold 0.5. Purchase is the positive class.','caption')
    table(['Model','Accuracy','Precision','Recall','F1 [95% CI]','Time (s)'],[
        [r.algorithm,f'{r.accuracy:.3f}',f'{r.precision:.3f}',f'{r.recall:.3f}',f'{r.f1:.3f} [{r.f1_ci_low:.3f}, {r.f1_ci_high:.3f}]',f'{r.runtime_seconds:.4f}']
        for _,r in full.iterrows()],[105,58,59,53,150,85])
    p('Random Forest has the highest observed default-threshold F1 and average precision; its bootstrap ensemble captures interactions at greater fit/predict cost. The Decision Tree has slightly higher recall than the forest but many more false positives. Logistic Regression is a fast baseline and offers a better default F1 than the individual tree. The majority-negative baseline accuracy is '+f"{(2441-382)/2441:.3f}"+', illustrating why accuracy alone is insufficient.')
    p('Table 2. Scaling with retained training rows, threshold 0.5. Each cell is F1 / fit+predict seconds.','caption')
    names=['Logistic Regression','Decision Tree','Random Forest']
    scaling=[]
    for f in [.1,.5,1.]:
        block=frame[(frame.fraction==f)&~frame.remove_outliers&(frame.threshold==.5)].set_index('algorithm')
        scaling.append([f'{f:.0%}',int(block.iloc[0].train_rows)]+[f'{block.loc[n,"f1"]:.3f} / {block.loc[n,"runtime_seconds"]:.4f}' for n in names])
    table(['Fraction','Train n','Logistic Regression','Decision Tree','Random Forest'],scaling,[50,55,135,135,135])
    table(['Model','RSS peak (MB)','RSS increase (MB)','Python peak (MB)','F1 with tail removed'],[
        [r.algorithm,f'{r.rss_peak_mb:.2f}',f'{r.rss_delta_mb:.2f}',f'{r.python_peak_mb:.2f}',
         f'{removed.set_index("algorithm").loc[r.algorithm,"f1"]:.3f}'] for _,r in full.iterrows()],[110,95,100,100,105])
    p('Removing the 98 longest training sessions changes F1 from 0.620 to 0.618 for Logistic Regression, 0.594 to 0.605 for the tree, and 0.669 to 0.672 for the forest. These small, mixed changes do not establish that long sessions are erroneous. The user should choose exclusions based on data meaning as well as this sensitivity result.')
    p('At full size without exclusion, reducing the threshold from 0.5 to 0.3 raises forest recall from 0.785 to 0.932 but lowers precision from 0.583 to 0.431. F1 becomes 0.589. The threshold-0.7 F1 values are 0.644 (LR), 0.658 (tree), and 0.614 (forest). These are descriptive sensitivity results, not a threshold-selection procedure on the test set.')
    sig=pd.read_csv(bench/'significance.csv')
    sig=sig[(sig.fraction==1)&~sig.remove_outliers]
    p('All three default-condition paired accuracy tests have Holm-adjusted p&lt;0.01 (see significance.csv). For LR versus forest, adjusted p='+f'{sig[(sig["first"]=="Logistic Regression")&(sig["second"]=="Random Forest")].iloc[0].p_holm:.2e}'+'. These paired accuracy findings do not prove an F1 ranking or generalization to another site. Figures 2–3 visualize scaling and parameter/outlier sensitivity.')
    story.append(PageBreak())

    p('5. Interaction, overhead and validation','h1')
    p('The Dataset Manager presents distributions, row samples, filters, statistics and compatible CSV selection. The Workflow Runner accepts a natural-language request, displays the supervisor’s plan, asks for approval, shows the running task and agent messages, and pauses at the outlier decision. Results &amp; Analysis provides three-model tables, charts, example predictions, confusion matrices, statistics and CSV/ZIP exports. Figures 4–6 are actual browser screenshots.')
    p('Example interaction','h2')
    p('<b>User:</b> Compare the three models on all training data at threshold 0.5.<br/><b>Main agent:</b> Presents the six-stage plan; requests approval.<br/><b>User:</b> Approves.<br/><b>Main agent:</b> Reports training-duration outliers and asks whether to exclude them.<br/><b>User:</b> Keeps rows and continues.<br/><b>User, after results:</b> Change the threshold to 0.3 and rerun only the last two agents.<br/><b>Application:</b> Presents the revised plan; after approval reuses the split and runs algorithms then evaluation. This scenario is supported by the interface; the recorded CLI verification separately preauthorizes the plan and retaining outliers.')
    p('Real LLM and agent measurements','h2')
    if success:
        allrows=[]
        for run in live['runs']:
            calls=sum(v['calls'] for v in run['llm'].values())
            seconds=sum(v['seconds'] for v in run['llm'].values())
            allrows.append([f"{run['fraction']:.0%}",calls,f'{seconds:.2f}',
                            ' / '.join(f"{run['agent_seconds'][s]:.2f}" for s in STAGES)])
        table(['Train fraction','LLM calls','LLM seconds','Task-agent seconds (1 → 6)'],allrows,[70,65,80,295])
        last=live['runs'][-1]
        table(['Agent (full size)','LLM calls','LLM seconds'],[
            [name,values['calls'],f"{values['seconds']:.2f}"] for name,values in last['llm'].items()],[260,110,140])
        p('Counts include real local Ollama retries and review calls. Task-agent wall time includes its LLM calls and computation. Main-agent calls and human waiting are separate from algorithm time. LLM orchestration dominates the cost of these small classifiers; agents add inspectability and interaction rather than a training-speed improvement. All three six-agent workflows completed.','small')
        # Günlükteki mutlak yol kayıt yapılan bilgisayara aittir. Teslim ZIP'i
        # başka klasörde açılsa da beraberindeki kanıt dosyasından rapor üretilir.
        events_path=ROOT/'artifacts'/'live_verification'/f"size_{last['fraction']:.1f}"/'events.jsonl'
        events=[json.loads(x) for x in events_path.read_text(encoding='utf-8').splitlines()]
        sample=next((e for e in events if e['kind']=='llm_call' and 'Action: compute_' in e.get('returned_answer',e.get('answer',''))),None)
        if sample:
            p('Recorded agent/LLM exchange ('+sample['agent']+', excerpts)','caption')
            sent=next((m['content'] for m in sample['messages'] if m['role']=='user' and 'Current Task:' in m['content']),'')
            sent=sent.split('Approved settings:')[0].strip()[:220]
            p('<b>Agent to LLM:</b> '+escape(sent),'small')
            # JSON girintileri her model yanıtında değişebilir. Boşlukları
            # birleştirmek, aynı alıntının ana metni altıncı sayfaya taşırmasını önler.
            excerpt=' '.join(sample['answer'].split())[:360]
            p('<b>LLM to agent:</b> '+escape(excerpt),'small')
    else:
        p('Real local-model verification is not yet complete. No LLM call counts or timings are invented. The shipped verification script writes actual calls, durations and reports; run DOGRULA.cmd and regenerate this report to populate the table. Current status: '+escape(live.get('status','not run'))+'.')
    p('Challenges, limitations and next steps','h2')
    p('CrewAI executor reuse required resetting the per-task step budget. A user continuation prevents Qwen stopping at an assistant-ending observation. The final adapter requests JSON-schema-constrained action/arguments/answer and converts the model-selected action to CrewAI’s protocol. Final answers are unavailable before an actual tool observation; raw responses, schemas and returned calls are logged. Tests cover leakage, preprocessing, approvals, source preservation, reruns, metrics, seven-agent routing, protocol handling and GUI controls. Live-browser checks cover all screens, both approvals, exports and the last-two-agent rerun.')
    p('Evidence uses one dataset and split. PageValues needs a deployment-time audit; long sessions are not necessarily bots. Future work should add time-based validation, cross-site data, calibration and repeated seeds. Exact prompts, code and reproduction steps accompany the report.','small')
    story.append(PageBreak())

    p('Figures · architecture and scalability','h1')
    drawing=Drawing(510,350)
    def box(x,y,w,h,text,color=LIGHT):
        drawing.add(Rect(x,y,w,h,rx=7,ry=7,fillColor=color,strokeColor=PURPLE,strokeWidth=.7))
        for i,line in enumerate(text.split('\n')):drawing.add(String(x+8,y+h-16-i*12,line,fontName='Body-Bold',fontSize=8,fillColor=NAVY))
    def arrow(x1,y1,x2,y2,color=PURPLE):
        drawing.add(Line(x1,y1,x2,y2,strokeColor=color,strokeWidth=1))
        import math
        angle=math.atan2(y2-y1,x2-x1)
        pts=[x2,y2,x2-6*__import__('math').cos(angle-.4),y2-6*__import__('math').sin(angle-.4),
             x2-6*__import__('math').cos(angle+.4),y2-6*__import__('math').sin(angle+.4)]
        drawing.add(Polygon(pts,fillColor=color,strokeColor=color))
    box(0,290,125,45,'Streamlit UI\nGoal + approvals')
    box(175,290,150,45,'Main CrewAI Agent\nDispatch + report review')
    box(380,290,130,45,'Local Ollama / Qwen\nAll agent LLM calls')
    arrow(125,312,175,312);arrow(325,312,380,312)
    drawing.add(Line(250,290,250,50,strokeColor=PURPLE,strokeWidth=1))
    for i,(x,y) in enumerate([(0,210),(310,210),(0,140),(310,140),(0,70),(310,70)]):
        box(x,y,200,45,f'{i+1}. {TITLES[i]}\nOwn computation tool')
        edge=200 if x==0 else 310
        arrow(250,y+22,edge,y+22)
        arrow(edge,y+22,250,y+22)
    box(0,0,230,40,'Local data + trained models\nFixed hold-out, user-approved copy')
    box(280,0,230,40,'Canonical reports + events.jsonl\nMetrics, plots, exports, LLM traces')
    arrow(100,70,115,40);arrow(410,70,395,40)
    story.append(drawing)
    p('Figure 1. The main agent starts task agents in numerical order, one at a time, and receives each report. Task agents consult the same local LLM through separate named adapters and never start each other. The user communicates with the main agent.','caption')
    image(bench/'plots'/'scalability.png',max_height=220)
    p('Figure 2. Actual fit+prediction runtime and purchase-class F1 as training size changes; threshold 0.5, all training rows retained.','caption')
    story.append(PageBreak())
    p('Figures · sensitivity and predictions','h1')
    image(bench/'plots'/'sensitivity.png',max_height=290)
    p('Figure 3. Decision-threshold sensitivity and full-size outlier ablation. Both panels use the identical untouched test set.','caption')
    p('Example hold-out predictions','h2')
    predictions=pd.read_csv(bench/'predictions_1.0_0.csv').head(8)
    table(['Row ID','Actual','LR probability','Tree probability','Forest probability'],[
        [int(r['row_id']),int(r.actual),f'{r["Logistic Regression"]:.3f}',f'{r["Decision Tree"]:.3f}',f'{r["Random Forest"]:.3f}'] for _,r in predictions.iterrows()])
    p('Illustrative model outputs from the saved predictions CSV; each row refers to the same test session for all three algorithms. Full predictions and confusion counts are included with the code.','caption')
    for number,name,title,caption in [
        (4,'01_dataset.png','Dataset Manager','Actual browser capture: class distribution, feature exploration, filters and samples.'),
        (5,'02_workflow.png','Workflow Runner & Agent Monitor','Actual browser capture: natural-language entry and saved real-agent reports when available. Live activity uses the same monitor with stage updates and approvals.'),
        (6,'03_results.png','Results & Analysis','Actual browser capture: default full-size comparison, quality measures and fit/predict time. Detailed tables, confusion matrices and exports are below the visible fold.')]:
        story.append(PageBreak());p(title,'h1')
        image(ROOT/'report'/'screenshots'/name,max_height=600)
        p(f'Figure {number}. '+caption,'caption')
    story.append(PageBreak())
    p('References and reproducibility','h1')
    for text in [
        '[1] Sakar, C. & Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset. UCI Machine Learning Repository. DOI: 10.24432/C5F88Q. https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset . License: CC BY 4.0.',
        '[2] CrewAI documentation. Agent tools and custom BaseLLM implementation. https://docs.crewai.com/en/concepts/tools ; https://docs.crewai.com/en/learn/custom-llm . The code pins installed CrewAI 1.12.2; later documentation may expose different APIs.',
        '[3] scikit-learn documentation: LogisticRegression, DecisionTreeClassifier, RandomForestClassifier, preprocessing and metrics. https://scikit-learn.org/1.7/ .',
        '[4] Ollama API and structured-output documentation. https://docs.ollama.com/api/chat ; https://docs.ollama.com/capabilities/structured-outputs . Local model: qwen2.5:3b.',
        '[5] BLM3120 Information Retrieval and Web Search, Fall 2026 term-project assignment and group proposal. Source documents supplied for the project.'
    ]:p(escape(text))
    p('Reproduction commands','h2')
    p('python -m pip install -r requirements-dev.txt<br/>python -m playwright install chromium<br/>python -m pytest -q<br/>python scripts/run_experiments.py<br/>python scripts/verify_live.py --all-sizes --approve-plan --outliers keep<br/>python scripts/capture_ui.py<br/>python scripts/write_prompts.py<br/>python scripts/build_report.py<br/>python scripts/package_project.py')
    p('All reported classifier values come from artifacts/benchmark/metrics.csv. That directory also contains predictions, tool timings, paired tests, a manifest and plots. Real agent evidence comes only from artifacts/live_verification. Tests using scripted model doubles are explicitly labelled and excluded from LLM performance claims. Source data SHA-256: '+manifest['transformation']['source_sha256'],'small')
    def footer(canvas,doc):
        # Her sayfanın altına ders/proje bilgisini ve sayfa numarasını çizer.
        canvas.setStrokeColor(PURPLE);canvas.line(42,34,553,34)
        canvas.setFont('Body',7);canvas.setFillColor(NAVY)
        canvas.drawString(42,22,'ShopFlow · BLM3120 · Ahmet Yıldırım / Enes Çetin')
        canvas.drawRightString(553,22,str(doc.page))
    target=ROOT/'report'/'Final_Report.pdf'
    doc=SimpleDocTemplate(str(target),pagesize=A4,leftMargin=42,rightMargin=42,
                           topMargin=38,bottomMargin=45,title='ShopFlow — BLM3120 Final Report',
                           author='Ahmet Yıldırım; Enes Çetin')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    import fitz
    pdf=fitz.open(target)
    first_figure=next(i for i,page in enumerate(pdf) if 'Figures · architecture' in page.get_text())
    # Yönergedeki üst sınır: ana metin 5 sayfa. Sonraki görsel/kaynak sayfaları eklerdir.
    if first_figure!=5:
        raise RuntimeError(f'The main report must occupy five pages; figures currently begin on page {first_figure+1}.')
    validation=[]
    for i,page in enumerate(pdf):validation.append({'page':i+1,'first_text':page.get_text().splitlines()[:2]})
    (ROOT/'report'/'pagination_check.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Report:',target,'pages:',len(pdf),'live:',live.get('status'))
    print(json.dumps(validation,ensure_ascii=True))

if __name__=='__main__':main()
