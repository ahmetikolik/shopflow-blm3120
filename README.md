# ShopFlow — BLM3120 Term Project

**Predicting Purchases from Online Shopping Sessions**

Ahmet Yıldırım (23011071) · Enes Çetin (22011042)

Yerel dil modeli kullanan **1 ana + 6 görev ajanı**, üç sınıflandırıcı ve üç ekranlı Streamlit uygulaması.
Ana ajan ve görev ajanları gerçek `crewai.Agent` nesneleridir. Çalışma sırasında sahte model ya da otomatik kurallı ajan yedeği kullanılmaz.

## Kodu anlatmaya hazırlanma

Kaynak dosyalarda Türkçe açıklama yorumları bulunur. [KOD_ANLATIMI.md](KOD_ANLATIMI.md), dosyaları okuma sırasını, gerçek fonksiyon çağrı akışını, basit metrik örneklerini ve hocanın isteyebileceği değişikliklerin kodda nerede yapılacağını açıklar. Süreli sunum planı için [DEMO.md](DEMO.md) dosyasını da okuyun.

## Başlatma

1. Python **3.11** ve [Ollama](https://ollama.com/) kurulu olmalı.
2. Windows'ta **KURULUM.cmd** dosyasını çalıştırın. Eksik paketleri yükler, UCI verisini doğrular, Ollama'yı başlatır ve gerekirse `qwen2.5:3b` modelini indirir.
3. **BASLAT.cmd** dosyasını açın. Tarayıcıdan **http://127.0.0.1:8501** adresine gidin.
4. **İş akışı** ekranına geçin. İsteğinizi yazıp **Planı hazırla** düğmesine basın. Ana ajanın planını **Onayla ve başlat** ile onaylayın.
5. Aykırı değer tespitinden sonra **Eğitim kopyasından çıkar** veya **Kayıtları koru ve devam et** seçin.
6. **Sonuçlar** ekranından karşılaştırmaları ve çıktıları indirin.

Komut satırıyla alternatif:

```powershell
python -m pip install -r requirements.txt
ollama pull qwen2.5:3b
# Ollama servisi açık olmalı.
python -m streamlit run app.py --server.address 127.0.0.1
```

API anahtarı varsayılan kurulumda gerekmez. İstenirse arayüzden OpenAI uyumlu bir uç nokta seçilebilir; gerekiyorsa anahtar `LLM_API_KEY` ortam değişkeninde tutulur. Kaynak koda anahtar yazmayın.

## Örnek komutlar

- `Üç modeli karşılaştır. Eğitim verisinin tamamını kullan, karar eşiği 0.5 olsun.`
- `Eşiği 0.3 yap, yalnızca son iki ajanı tekrar çalıştır.`
- `Eğitim verisinin yüzde 50'sini kullan, karar ağacının maksimum derinliği 6 olsun.`
- `Süre bakımından üst yüzde 1'lik aykırı oturumları tespit et.`

Arayüz bu projedeki UCI şemasına ve üç seçilmiş algoritmaya odaklıdır. Farklı algoritma ailesi isteği açıklamayla reddedilir. Aynı şemada, en fazla 20 MB başka CSV veri ekranından seçilebilir.

## Mimari ve dosyalar

| Dosya | Görev |
|---|---|
| `app.py` | Veri, iş akışı/ajan monitörü, sonuç ekranları |
| `shopflow/agents.py` | CrewAI ajanları, kısıtlı araçlar, doğal dil planı, gerçek LLM çağrıları |
| `shopflow/workflow.py` | Onaylar, aşama sırası, veri bilimi araçları ve yeniden çalıştırma |
| `shopflow/data.py` | Temizleme, eğitim/test ayırma, özellikler ve aykırı değerler |
| `shopflow/metrics.py` | Üç model, süre/bellek ölçümü, başarı ve istatistik testleri |
| `shopflow/experiments.py` | Kontrollü 18 eğitim / 54 eşik karşılaştırması |
| `artifacts/benchmark/` | Gerçek veriyle ölçülmüş deneyler ve grafikler |
| `artifacts/live_verification/` | Varsa gerçek Qwen ajan günlükleri ve veri boyutu karşılaştırmaları |
| `report/Final_Report.pdf` | Teslim raporu |
| `DEMO.md` | 4–5 dakikalık sunum ve değişiklik rehberi |
| `PROMPTS.md` | Kullanılan tam uygulama promptları |

Görev sırası: `transform → filter → features → outliers → algorithms → evaluation`.
Ana ajan alt ajanların başlatma araçlarını kullanır. Görev ajanlarında yalnızca kendi hesaplama aracı vardır; birbirlerini başlatamazlar. Her aşamada ana ajan LLM'e danışır, görev ajanını çalıştırır, raporunu alır ve LLM ile değerlendirir. Python korumaları yetkisiz sıralamayı ve onaysız çıkarma işlemini engeller. CrewAI 1.12.2'de her görev başında yürütücü yenilenerek adım bütçesi sıfırlanır.

Yerel LLM, Ollama'nın JSON şema biçimiyle `action`, `arguments`, `answer` alanlarını döndürür. Uyarlama, **modelin seçtiği** aracı CrewAI'nin çağrı biçimine çevirir; araç seçimi yapmaz. Gerçek araç gözlemi gelmeden `final_answer` seçeneği sunulmaz. Gönderilen şema, ham model yanıtı ve CrewAI'ye dönen biçim günlükte birlikte tutulur.

## Veri ve deney tasarımı

Kaynak: Sakar & Kastro (2018), [Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset), DOI **10.24432/C5F88Q**, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Kaynak CSV değiştirilmeden, bu atıfla dağıtılır; temizlenmiş çalışma kopyaları ve deney çıktıları bu projenin türevleridir.

- Ham veri: **12.330 oturum, 17 özellik**, hedef `Revenue`.
- 125 tamamen aynı satır ayrımdan önce çıkarılır; kalan 12.205 satırın 9.764'ü eğitim, 2.441'i testtir. `random_state=42`, stratified %80/%20 ayrım.
- Sayısal medyan doldurma ve standardizasyon; kategorik en sık değer doldurma ve one-hot encoding yalnızca eğitimde öğrenilir.
- `TotalDuration` ve `TotalPages` eklenir. Tam veri deneyinde 76 kodlanmış özellik oluşur.
- Süre toplamı eğitim kümesinin %99 kantilini aşan 98 oturum aykırı kabul edilir. Bu tanım tek başına bot veya veri hatası kanıtı değildir. Test kayıtları çıkarılmaz; ham CSV değiştirilmez.
- Logistic Regression (max_iter=2000), Decision Tree (max_depth=8, min_samples_leaf=5), Random Forest (120 ağaç, max_depth=12, min_samples_leaf=3, n_jobs=1). Üçünde de class_weight='balanced'.
- Eğitim oranları %10/%50/%100; eşikler 0.3/0.5/0.7; aykırı değerleri koruma/çıkarma: **18 model eğitimi, 54 ölçüm satırı**. Her karşılaştırmada aynı test kümesi kullanılır.
- Ölçümler: satın alma sınıfı precision/recall/F1, accuracy, ROC-AUC, average precision, karışıklık matrisi, 1.000 bootstrap örneğiyle F1 %95 aralığı. McNemar kesin testi + üçlü karşılaştırmada Holm düzeltmesi (0.5 eşik).
- Süre: fit, predict ve araç/ajan/LLM süreleri ayrı tutulur. Bellek: 10 ms aralıkla RSS tepe ve tabana göre artış; ayrıca Python `tracemalloc` tepe kullanımı. RSS süreç tabanını da içerir ve kısa sıçramaları kaçırabilir.

Kontrollü deneyler LLM'i tekrar çağırmadan aynı hesaplama araçlarını kullanır. Bunların araç süreleri, gerçek ajan çalışma süreleri olarak sunulmaz. Gerçek ajan süreleri ve LLM çağrıları ayrı günlüklerden alınır.

## Tekrar üretme ve doğrulama

Raporu ve tarayıcı kontrollerini de yeniden üretmek için ek araçları kurun:

```powershell
python -m pip install -r requirements-dev.txt
python -m playwright install chromium
```

Ardından aşağıdaki adımları çalıştırabilirsiniz. PDF üretimi Windows Arial fontlarını kullanır.

```powershell
python -m pytest -q
python scripts/run_experiments.py
python scripts/verify_live.py --all-sizes --approve-plan --outliers keep
python scripts/capture_ui.py
python scripts/build_report.py
python scripts/package_project.py
```

**DOGRULA.cmd**, gerçek yerel LLM ile üç veri boyutunda iş akışını çalıştırır. Komut satırındaki onay açıkça kaydedilir; aykırı kayıtlar korunur. Başarısız gerçek model çağrısı sahte çıktıyla tamamlanmaz.

Komut ortamı açık Ollama uygulamasının portuna erişemiyorsa `python scripts/run_local_verification.py` ayrı bir yerel Ollama sürecini 11435 portunda açar, mevcut model dosyalarını kullanır, doğrulamayı yapar ve kendi açtığı süreci kapatır. Mevcut Ollama uygulaması ve ayarları değiştirilmez.

`python scripts/run_local_verification.py --ui-only`, gerçek tarayıcı ve Qwen ile plan onayını, aykırı değerleri çıkarma onayını, altı ajanı, CSV/ZIP indirmelerini ve yalnızca son iki ajanın yeniden çalışmasını sınar. Kayıt: `artifacts/ui_audit/verification.json`. Bütün kontrolleri ve teslim paketini sırayla yenilemek için `python scripts/final_validation.py --start-now` kullanılır.

`tests/test_agents.py` yalnızca protokol testinde açıkça `TEST_DOUBLE_NOT_A_LANGUAGE_MODEL` adında bir test dublörü kullanır; ölçülmüş LLM performansı üretmez. Çalışan uygulama bu sınıfı içe aktarmaz.

Her çalışmada `state.json`, `events.jsonl`, altı görev raporu, eğitim/test satır kimlikleri, tahminler, metrikler, istatistik testleri ve grafikler yazılır. LLM günlüğü her çağrının ajanını, gönderilen mesajını, gerçek yanıtını, süresini ve hatasını içerir. Eğitim modelleri yerel `trained_models.joblib` dosyasına kaydedilir; uygulama dışarıdan pickle/joblib yüklemez.

## Sınırlar

Karar eşikleri test setinde yalnızca duyarlılık analizi amacıyla gösterilir; üretim eşiği test başarısına göre seçilmemelidir. Bunun için ayrı doğrulama kümesi gerekir. `PageValues` geçmiş değer ölçümü içerir; verinin ne zaman üretildiği sahaya alınmadan denetlenmeli, erken oturum tahmini iddiası kurulmamalıdır. Sonuçlar tek veri kümesine ve sabit ayrıma aittir. LLM yanıtları aynı sıcaklıkta bile değişebilir. Tek kullanıcıyla yerel çalıştırma hedeflenmiştir.

## Teslim

`TP_23011071_22011042.zip`: kaynaklar + veri atfı + rapor + ölçülmüş çıktılar.
Adres: **blm3581ir@gmail.com**.
Konu: **[TermProject] 23011071 – Ahmet Yıldırım / 22011042 – Enes Çetin**.
Son tarih: **13 Aralık 2026, 23.59**. Dosyayı kendiniz e-postaya ekleyip gönderin.
