# ShopFlow kodunu anlama ve hocaya anlatma rehberi

Bu belgeyi okurken yanınızda kodu da açın. Kaynak dosyalardaki `#` ile başlayan Türkçe yorumlar, ilgili işlemin neden yapıldığını açıklar. Yorumlar Python tarafından çalıştırılmaz. Modelin kullandığı İngilizce prompt metinleri ayrı olarak korunmuştur.

## 1. Projeyi 30 saniyede nasıl anlatabilirsiniz?

> “Bir internet mağazasındaki ziyaret oturumunun satın almayla sonuçlanıp sonuçlanmayacağını tahmin ediyoruz. Aynı veri üzerinde Logistic Regression, Decision Tree ve Random Forest'ı karşılaştırıyoruz. Bir ana ajan altı görev ajanını sırayla çalıştırıyor. Dil modeli yapılacak eylemi seçiyor; veri işlemlerini, model eğitimini ve başarı ölçümlerini Python araçları hesaplıyor. Kullanıcı planı onaylıyor, aykırı oturumlarla ilgili karar veriyor ve sonuçları arayüzden karşılaştırıyor.”

Buradaki iki model grubunu ayırın:

| Model grubu | Bu projedeki örnekler | Görevi |
|---|---|---|
| Dil modeli / LLM | Ollama üzerinden Qwen2.5:3b | Kullanıcı isteğini yorumlamak, izinli araç/ajan çağrısını seçmek, raporu incelemek |
| Sınıflandırıcılar | Logistic Regression, Decision Tree, Random Forest | Eğitim örneklerinden öğrenerek test oturumlarının satın alma olasılığını tahmin etmek |

## 2. Dosyaları hangi sırayla okuyalım?

| Sıra | Dosya | Arayacağınız yer | Temel soru |
|---|---|---|---|
| 1 | `shopflow/config.py` | `Settings`, `STAGES`, sütun listeleri | Hangi ayarlar ve altı aşama var? |
| 2 | `app.py` | `Planı hazırla`, `start_worker`, `monitor` | Kullanıcının düğmeye basması hangi işlemi başlatıyor? |
| 3 | `shopflow/agents.py` | `Orchestrator`, `LoggedLLM`, iki araç sınıfı | Yedi ajan nasıl kuruluyor ve modele nasıl bağlanıyor? |
| 4 | `shopflow/workflow.py` | `execute` ve `_transform` ... `_evaluation` | Her aşama gerçekte hangi veriyi ve hesabı kullanıyor? |
| 5 | `shopflow/data.py` | `clean_split`, `build_features`, `detect_outliers` | Veriyi modele nasıl hazırlıyoruz? |
| 6 | `shopflow/metrics.py` | `estimators`, `measured_fit`, `quality` | Üç model nasıl öğreniyor ve neyle karşılaştırılıyor? |
| 7 | `shopflow/storage.py`, `plots.py` | `EventLog`, grafik fonksiyonları | Kanıtları ve sonuçları nasıl saklayıp gösteriyoruz? |
| 8 | `shopflow/experiments.py` | `benchmark` | Veri boyutu, aykırı değerler ve eşik deneyleri nasıl kuruluyor? |

`scripts` klasörü kurulum, doğrulama, ekran görüntüsü, rapor ve paketleme yardımcılarını içerir. Sunumda önce ana uygulama ve `shopflow` dosyalarını öğrenin; ardından yardımcı dosyaların amacına bakın.

## 3. Python'da kullanılan birkaç temel kavram

- `def`: bir fonksiyon tanımlar. `clean_split(...)` gibi çağırınca içindeki işlemler yürür.
- `class`: veri ve davranışı birlikte tutan nesnenin tanımıdır. `Workflow(...)` bir çalışma nesnesi oluşturur.
- `self`: o nesnenin kendisidir. `self.test`, aynı çalışmanın test tablosunu farklı metotlar arasında saklar.
- `dict` / sözlük: anahtar-değer eşleşmesidir. `{'threshold': 0.3}` bir ayarı, `{'f1': 0.669}` bir ölçümü taşıyabilir.
- `DataFrame`: pandas'ın satır/sütun tablosudur. CSV okununca bu biçimde tutulur.
- `X`: modelin giriş özellikleri; `y`: öğrenilecek gerçek sonuçlardır. Burada `y`, `Revenue` sütunudur.
- `return`: fonksiyonun çıktısını çağıran yere verir. `raise` ise bir sorun olduğunda hatayı üst katmana bildirir.
- `try / except / finally`: normal çalışma, hata yakalama ve her durumda yapılacak temizlik bölümleridir.
- `True / False` maske: tutulacak veya işaretlenecek satırları belirtir. `~mask` maskeyi ters çevirir.

## 4. Kullanıcıdan hesaplamaya kadar somut çağrı akışı

Örneğin filtreleme aşamasını anlatırken şu izlemeyi yapın:

1. Kullanıcı `app.py` ekranından planı onaylar. `Workflow.approve_plan()` onayı kaydeder.
2. `start_worker()` arka plan thread'ini başlatır; thread `controller.step()` çağırır.
3. `Orchestrator.step()`, sıradaki aşamayı ve önceki raporların özetlerini ana ajana verir.
4. Ana ajan gerçek LLM'e danışır ve `start_filter_agent` aracını seçer.
5. `StartTaskAgent._run()` ilgili görev için `Orchestrator.run_task()` çağırır.
6. Filtreleme ajanı LLM'e danışarak `compute_filter` aracını seçer.
7. `DataOperation._run()` onaylı ayarları kontrol edip `Workflow.execute('filter')` çağırır.
8. `Workflow.execute()` sıralamayı kontrol eder ve `_filter()` metodunu çalıştırır. `_filter()` içinde `clean_split()` gerçek tabloyu temizleyip ayırır.
9. Sayısal araç raporu kaydedilir. Görev ajanı ve ana ajan sonucu LLM ile inceler; sonraki turda yeni aşamaya geçilir.

`LoggedLLM.call()` içinde gerçek `/api/chat` isteğini gösterebilirsiniz. Modelin seçimi JSON `action`, `arguments`, `answer` alanlarıyla gelir. Adaptör bu seçimi CrewAI'nin araç çağrı biçimine çevirir. Hangi aşamanın izinli olduğu ayrıca Python ile korunur.

**Neden hem prompt hem Python kontrolü var?** Prompt modele ne yapmasını istediğimizi söyler. Python kontrolü ise onaysız işlem veya sıra atlama girişimini gerçekten engeller. Dil modelinin talimata her zaman kusursuz uyacağını varsaymıyoruz.

## 5. Altı görev ajanının yaptığı iş

| Ajan | Ne alır? | Gerçekte ne yapar? | Ne raporlar? |
|---|---|---|---|
| 1. Dönüştürme | Ham CSV | Türleri ve eksik değer gösterimlerini düzenler | Satır/özellik sayıları ve dosya özeti |
| 2. Filtreleme | Düzenlenmiş tablo | Geçersiz ve yinelenen kayıtları çıkarır; eğitim/test ayırır | Çıkarma sayıları, eğitim/test boyutları |
| 3. Özellik çıkarma | Eğitim ve test tabloları | Eğitimde doldurma, ölçekleme, one-hot kurallarını öğrenir; iki yeni özellik ekler | Matris boyutu ve özellik adları |
| 4. Aykırı değer tespiti | Eğitim oturumları | Toplam süresi eğitimdeki %99 kantilini aşanları işaretler | Yöntem, süre sınırı, aykırı sayısı |
| 5. Algoritmalar | Onaylı eğitim kopyası ve test girdileri | Üç modeli eğitir ve satın alma olasılıklarını üretir | Parametreler, eğitim/tahmin süreleri, bellek |
| 6. Değerlendirme | Test cevapları ve olasılıklar | Başarı ölçümleri, karışıklık matrisi, aralıklar ve eşleştirilmiş testleri hesaplar | Üç modelin karşılaştırılabilir sonuçları |

## 6. Eğitim/test ayrımını neden böyle yaptık?

`clean_split()` içindeki `train_test_split` varsayılan olarak %80 eğitim, %20 test ayırır. `stratify=Revenue`, satın alan/almayan oranlarının yaklaşık korunmasını sağlar. `seed=42`, rastgele seçimin tekrar üretilebilmesi içindir.

Tamamen aynı satırlar ayrımdan **önce** çıkarılır. Böylece aynı kaydın bir kopyası eğitimde, diğeri testte bulunmaz. Hazır veri için 12.330 ham kayıttan 125 yinelenen kayıt çıkarılır; 12.205 kayıt, 9.764 eğitim ve 2.441 test olarak ayrılır.

`build_features()` içinde şu iki satır önemli:

```python
X_train = transformer.fit_transform(representation(train))
X_test = transformer.transform(representation(test))
```

İlk satır dönüşüm kurallarını eğitimde öğrenir. İkinci satır, aynı kuralları teste uygular. Test üzerinde tekrar `fit` yapmıyoruz. `Revenue` de özelliklerden çıkarılır. Bunlar veri sızıntısını önleme adımlarıdır.

One-hot encoding, bir kategoriyi ayrı 0/1 sütunlarıyla temsil eder. Örneğin `Month_Nov=1`, oturumun kasımda olduğunu belirtir. Bu nedenle 17 ham özellik, eklenen iki özellik ve kategori sütunlarının açılmasıyla tam veri çalışmasında 76 kodlanmış özelliğe dönüşür.

## 7. Üç modeli nasıl ayırarak anlatırız?

- **Logistic Regression:** Satın alma log-olasılık oranını özelliklerin ağırlıklı toplamıyla modeller. Hızlı, yaygın bir başlangıç yöntemidir. Adında regression olsa da burada ikili sınıflandırma yapar.
- **Decision Tree:** “Bu özellik şu sınırdan büyük mü?” gibi koşullarla dallara ayrılır. Doğrusal olmayan ilişkileri yakalayabilir. Derinliği büyütmek daha karmaşık kurallar ve aşırı öğrenme riski doğurabilir.
- **Random Forest:** Farklı bootstrap örnekleri ve özellik alt kümeleriyle birçok ağaç kurar. Bu uygulamada ağaçların sınıf olasılıkları ortalanır. Tek ağacın değişkenliğini azaltabilir; eğitim ve tahmin maliyeti artar.

`metrics.py / estimators()` içinde gerçek sınıfları gösterin. Üç model de aynı hazırlanmış eğitim ve test girdilerini kullanır. `class_weight='balanced'` azınlık sınıfının ağırlığını artırır; yeni kayıt üretmez.

## 8. Eşik ile başarı ölçümlerini örnek üzerinden anlayalım

Bir model `0.42` satın alma olasılığı üretsin:

| Karar eşiği | Sonuç | Sebep |
|---|---|---|
| 0.5 | Satın almaz (0) | 0.42, 0.5'in altında |
| 0.3 | Satın alır (1) | 0.42, 0.3'ün üstünde |

Eşik azalınca aynı olasılıklar içinden daha çok oturum pozitif sayılır. Recall artabilir veya aynı kalır; precision'ın nasıl değiştiğine ayrıca bakmak gerekir.

**Öğretici örnek — gerçek deney sonucu değildir:** 1.000 oturumun 100'ünde satın alma olsun. Model 80 satın almayı yakalasın, 20'sini kaçırsın; satın almayan 40 oturuma da yanlışlıkla satın alacak desin. Geri kalan 860 oturumu doğru negatif bulmuş olur.

| Ölçüm | Hesap | Anlam |
|---|---|---|
| Accuracy | (80 + 860) / 1.000 = %94 | Toplamda doğru bildiklerimiz |
| Precision | 80 / (80 + 40) ≈ %66,7 | Satın alacak dediklerimizin doğruluğu |
| Recall | 80 / (80 + 20) = %80 | Gerçek satın almaları yakalama oranı |
| F1 | 2 × 80 / (2 × 80 + 40 + 20) ≈ %72,7 | Precision ve recall dengesi |

Veri dengesiz olduğundan sadece accuracy anlatmayın. Her oturuma “satın almaz” demek yüksek doğruluk verebilir ama hiçbir satın almayı yakalayamaz. ROC-AUC ve average precision ise tek bir eşikten daha geniş bir olasılık sıralaması değerlendirmesi sağlar.

## 9. Aykırı değer ve deney düzeni

Toplam sürenin eğitimdeki %99 kantili hesaplanır; onu aşan oturumlar işaretlenir. Tam eğitim kümesinde bu yöntem 98 oturumu işaretler. Uzun oturumların gerçekten bot veya hatalı kayıt olduğu sonucuna sadece bu yöntemle varamayız.

Kullanıcı çıkarma onayı verirse işlem eğitim kopyasına uygulanır. Ham CSV korunur ve test kayıtları çıkarılmaz. Dönüşüm kuralları da seçilen yeni eğitim kopyasında yeniden öğrenilir.

`experiments.py` içindeki deney düzeni:

- 3 eğitim boyutu: %10, %50, %100.
- 2 aykırı değer koşulu: koru, çıkar.
- 3 algoritma: toplam **18 model eğitimi**.
- Her olasılık çıktısına 3 eşik: 0.3, 0.5, 0.7; toplam **54 değerlendirme satırı**.

Bu kontrollü deneyler hesaplama araçlarını doğrudan kullanır. Gerçek ajan/LLM süreleri ayrıca `verify_live.py` ile ölçülür. Araç süresine “ajanın toplam süresi” demeyin.

## 10. Bellek, bootstrap ve istatistik hakkında yeterli açıklama

- **Süre:** `perf_counter` ile eğitim ve tahmin ayrı ölçülür. Ajan süresine LLM görüşmeleri ve yönetim de dahildir.
- **RSS:** Sürecin RAM kullanımıdır; Python ve kütüphaneler de bu değere dahildir. Başlangıca göre artış ayrıca verilir. 10 ms örnekleme çok kısa sıçramaları kaçırabilir.
- **tracemalloc:** Python ayırmalarının tepesini izler. Bütün C/GPU belleğini ölçtüğü söylenmemelidir.
- **Bootstrap F1 aralığı:** Sabit test tahminlerinden yerine koyarak 1.000 örneklem seçilir. F1 dağılımının %2,5 ve %97,5 noktaları aralık olarak sunulur. Burada modeller tekrar eğitilmez; aralık tüm eğitim belirsizliğini kapsamaz.
- **McNemar testi:** Aynı test oturumlarında bir modelin doğru, diğerinin yanlış bildiği kayıtlara bakar. F1 farkını doğrudan test etmez. Üç ikili karşılaştırmaya Holm düzeltmesi uygulanır.

## 11. Hoca bir değişiklik isterse açılacak yerler

| İstek / soru | Bakılacak yer | Anlatılacak sonuç |
|---|---|---|
| Eşiği 0.3 yap | `Settings.threshold`, `quality`, `Workflow.rerun` | Olasılıktan sınıf üretme kuralı değişir |
| Karar ağacının derinliğini 4 yap | `Settings.tree_depth`, `estimators` | Ağaç daha sığ olur; karmaşıklık/başarı değişebilir |
| Random Forest ağaç sayısını değiştir | `Settings.forest_trees`, `estimators` | Model sayısı ve eğitim maliyeti değişir |
| Aykırı değer sınırını değiştir | `Settings.outlier_quantile`, `detect_outliers` | Hangi eğitim oturumlarının işaretlendiği değişir |
| Satırları koru | `decide_outliers(False)` | Tespit yapılır, eğitimden kayıt çıkarılmaz |
| Ajan raporuna yeni sayı ekle | `Workflow._ilgili_asama` metodunun rapor sözlüğü | Sayı gerçek araç hesabından üretilmeli |
| Son iki ajanı yeniden çalıştır | `Workflow.rerun`, `Orchestrator.step` | İlk dört aşamanın kaydı tutulur, yeni plan onaylanır |
| LLM gerçekten çağrılmış mı? | `LoggedLLM.call`, `events.jsonl`, `llm_summary.json` | Gerçek istek/yanıt ve süreler gösterilir |
| Ajanlar birbirini başlatabilir mi? | `tools=[tool]`, `allow_delegation=False`, `StartTaskAgent` | Başlatma yetkisi ana ajandadır |

`DEMO.md` içinde süreli sunum akışı da var. İki grup üyesi de özellikle `agents.py`, `workflow.py`, `data.py` ve `metrics.py` dosyalarındaki bağlantıyı takip edebilmeli.
