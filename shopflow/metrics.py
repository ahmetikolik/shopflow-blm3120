# Satın alma tahminini yapan üç klasik ML modeli ve değerlendirme işlemleri.
# Ajanın dil modeli işi yönetir; model eğitimi ve bütün sayısal ölçümler burada yapılır.
import threading
import time
import tracemalloc
import numpy as np
import psutil
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

def estimators(settings):
    # Her çağrıda yeni, henüz eğitilmemiş üç model döner.
    # Logistic Regression: özelliklerden satın almanın doğrusal log-olasılık oranını öğrenir.
    # Decision Tree: özellikler üzerinde koşullar sorarak dallara ayrılır.
    # Random Forest: farklı ağaçların sınıf olasılıklarını ortalayarak tahmin üretir.
    # class_weight='balanced', azınlıktaki satın alma sınıfına daha fazla ağırlık verir;
    # veri kümesine yeni satır eklemez. random_state, rastgele işlemleri tekrar üretir.
    # max_depth ağaç derinliğini, min_samples_leaf yapraktaki en az örnek sayısını sınırlar.
    return {
        'Logistic Regression': LogisticRegression(max_iter=2000, class_weight='balanced', random_state=settings.seed),
        'Decision Tree': DecisionTreeClassifier(max_depth=settings.tree_depth, min_samples_leaf=5,
                                                class_weight='balanced', random_state=settings.seed),
        'Random Forest': RandomForestClassifier(n_estimators=settings.forest_trees, max_depth=12,
                                                min_samples_leaf=3, class_weight='balanced',
                                                n_jobs=1, random_state=settings.seed)
    }

def measured_fit(model, X_train, y_train, X_test):
    """RSS sampled every 10 ms; Python allocator peak reported separately."""
    # X_train öğrenme girdileri, y_train bu girdilerin gerçek satın alma sonuçlarıdır.
    # X_test ise sadece tahmin içindir; bu fonksiyona test cevaplarını vermiyoruz.
    # RSS, Python sürecinin RAM kullanımını ölçer; yalnızca modelin boyutu değildir.
    process = psutil.Process()
    baseline = process.memory_info().rss
    readings = [baseline]
    done = threading.Event()
    def sample():
        # Ayrı bir küçük thread, eğitim sürerken 10 ms arayla RAM'i gözlemler.
        # Çok kısa bellek sıçramaları bu örnekleme aralığında kaçabilir.
        while not done.wait(.01): readings.append(process.memory_info().rss)
    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    # tracemalloc Python ayırmalarını izler. RSS ve Python tepe belleği bu yüzden
    # farklı ölçümlerdir; bütün yerel kütüphane/GPU belleğini aynı şey gibi yorumlamayın.
    tracemalloc.start()
    start = time.perf_counter()
    try:
        # fit: modelin parametrelerini eğitim örneklerinden öğrenmesi.
        model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        predict_start = time.perf_counter()
        # predict_proba iki sütun verir: [satın almama, satın alma].
        # [:, 1] bütün satırların satın alma (pozitif sınıf) olasılığını seçer.
        probabilities = model.predict_proba(X_test)[:, 1]
        predict_seconds = time.perf_counter()-predict_start
        _, python_peak = tracemalloc.get_traced_memory()
        readings.append(process.memory_info().rss)
    finally:
        # Eğitim hata verse bile ölçüm thread'ini durdurup kaynakları temizleriz.
        tracemalloc.stop()
        done.set()
        thread.join()
    return probabilities, {'fit_seconds': fit_seconds, 'predict_seconds': predict_seconds,
                           'runtime_seconds': fit_seconds+predict_seconds,
                           'rss_peak_mb': max(readings)/2**20,
                           'rss_delta_mb': max(0, max(readings)-baseline)/2**20,
                           'python_peak_mb': python_peak/2**20}

def quality(y, probabilities, threshold=.5):
    # y = gerçek 0/1 cevaplar; probabilities = modelin tahmin ettiği olasılıklar.
    # Örnek: olasılık 0.42 ise eşik 0.5'te 0, eşik 0.3'te 1 sonucu çıkar.
    # Eşik değiştirmek, sabit olasılıklara farklı karar kuralı uygulamaktır.
    predicted = (np.asarray(probabilities) >= threshold).astype(int)
    # Karışıklık matrisi: TN doğru negatif, FP yanlış pozitif,
    # FN kaçırılan satın alma, TP doğru bulunan satın almadır.
    # Accuracy: tüm tahminlerin ne kadarı doğru?
    # Precision: satın alacak dediğimiz oturumların ne kadarı gerçekten aldı?
    # Recall: gerçek satın almaların ne kadarını yakaladık?
    # F1: precision ve recall'un harmonik ortalaması (2*P*R/(P+R)).
    # ROC-AUC ve average precision, tek bir eşik yerine olasılık sıralamasını değerlendirir.
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {'accuracy': accuracy_score(y, predicted),
            'precision': precision_score(y, predicted, zero_division=0),
            'recall': recall_score(y, predicted, zero_division=0),
            'f1': f1_score(y, predicted, zero_division=0),
            'roc_auc': roc_auc_score(y, probabilities),
            'average_precision': average_precision_score(y, probabilities),
            'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}

def bootstrap_f1(y, probabilities, threshold=.5, seed=42, repetitions=1000):
    """Test-row bootstrap, fixed predictions; no refitting or tuning on test labels."""
    # Burada modeli tekrar eğitmiyoruz. Sabit test tahminlerinden, yerine koyarak
    # aynı sayıda satır seçip F1'i 1000 kez ölçüyoruz. Bir satır bir turda tekrar seçilebilir.
    # Amaç: bu sabit modeller için test örneklemesindeki değişkenliği yaklaşık göstermek.
    y = np.asarray(y)
    pred = np.asarray(probabilities) >= threshold
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(repetitions):
        ids = rng.integers(0, len(y), size=len(y))
        truth, p = y[ids], pred[ids]
        tp = np.count_nonzero((truth == 1) & p)
        denom = np.count_nonzero(truth == 1) + np.count_nonzero(p)
        scores.append(2*tp/denom if denom else 0.)
    # F1 dağılımının %2.5 ve %97.5 noktaları, yüzdelik %95 aralığını verir.
    # Bu aralık tüm eğitim belirsizliğini kapsamaz; ayrı bir doğrulama seti yerine geçmez.
    return [float(x) for x in np.quantile(scores, [.025, .975])]

def paired_tests(y, probabilities, threshold=.5):
    """Exact McNemar test on paired errors, Holm correction for three comparisons."""
    # Aynı test satırlarında iki modeli eşleştiriyoruz. Özellikle birinin doğru,
    # diğerinin yanlış bildiği kayıt sayılarına bakılır (McNemar'ın kesin testi).
    # Bu, F1 farkının testi değil; eşleştirilmiş doğru/yanlış sonuçların karşılaştırmasıdır.
    names = list(probabilities)
    y = np.asarray(y)
    results = []
    for i, first in enumerate(names):
        for second in names[i+1:]:
            a = (np.asarray(probabilities[first]) >= threshold) == y
            b = (np.asarray(probabilities[second]) >= threshold) == y
            n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
            # H0 altında iki tür uyuşmazlık eşit olasılıklıdır (0.5).
            # Hiç uyuşmazlık yoksa modellerin hata sonuçları aynı, p-değeri 1 olur.
            p = float(binomtest(min(n01, n10), n01+n10, .5).pvalue) if n01+n10 else 1.
            results.append({'first': first, 'second': second, 'first_only_correct': n10,
                            'second_only_correct': n01, 'p_value': p})
    # Üç model, üç ikili karşılaştırma verir. Holm düzeltmesi, bu üç testte
    # tesadüfen anlamlı sonuç bulma riskini kontrol etmek için p-değerlerini düzeltir.
    ordered = sorted(results, key=lambda x: x['p_value'])
    previous = 0.
    for rank, row in enumerate(ordered):
        row['p_holm'] = min(1., max(previous, row['p_value']*(len(ordered)-rank)))
        previous = row['p_holm']
    return results
