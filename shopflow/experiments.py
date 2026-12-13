"""Controlled benchmarks use the same computational tools without paying repeated LLM overhead.
Real agent runtimes and calls are measured separately by the CLI agent runs.
"""
# Kontrollü deney: bir seferde seçili deney koşullarını karşılaştırırız.
# Aynı hesaplama fonksiyonlarını doğrudan kullanır; burada ölçülen süreler araç/model
# süreleridir. Gerçek LLM/ajan süreleri verify_live.py çalışmalarından ayrıca gelir.
from dataclasses import replace
from pathlib import Path
import time
import pandas as pd
from .config import ROOT, Settings
from .data import build_features, detect_outliers, subset_train
from .metrics import estimators, measured_fit, quality, paired_tests, bootstrap_f1
from .workflow import Workflow
from .storage import write_json
from .plots import benchmark_plots, workflow_plots

def benchmark(settings=None, folder=None, progress=None):
    # Ham veriyi bir kez temizleyip ayırırız. Bütün deneyler aynı test kümesini kullanır.
    settings = settings or Settings()
    folder = Path(folder or ROOT/'artifacts'/'benchmark')
    folder.mkdir(parents=True, exist_ok=True)
    base = Workflow(settings, folder/'preparation')
    base.approve_plan()
    base.execute('transform')
    base.execute('filter')
    rows, stages, significance = [], [], []
    total = time.perf_counter()
    for fraction in [.1, .5, 1.]:
        # 1. değişken: eğitim verisinin %10, %50 veya %100'ünü kullanmak.
        train = subset_train(base.full_train, fraction, settings.seed)
        start = time.perf_counter()
        _, _, _, feature_report = build_features(train, base.test)
        feature_seconds = time.perf_counter()-start
        start = time.perf_counter()
        mask, outliers = detect_outliers(train, settings.outlier_quantile)
        outlier_seconds = time.perf_counter()-start
        for remove in [False, True]:
            # 2. değişken: eğitimde uzun oturumları korumak / çıkarmak.
            # Her durumda dönüşümler o koşulun seçilmiş eğitim satırlarında öğrenilir.
            selected = train.loc[~mask] if remove else train
            start = time.perf_counter()
            X, Xt, transformer, feature_report = build_features(selected, base.test)
            prep_seconds = time.perf_counter()-start
            probabilities, fit_total, eval_total = {}, 0., 0.
            for name, model in estimators(settings).items():
                # 3 model x 3 veri boyutu x 2 aykırı değer seçimi = 18 model eğitimi.
                p, measured = measured_fit(model, X, selected.Revenue, Xt)
                fit_total += measured['runtime_seconds']
                probabilities[name] = p
                for threshold in [.3, .5, .7]:
                    # 3. değişken: karar eşiği. Sabit olasılıklara üç eşik uygulanır;
                    # aynı modeli eşik başına tekrar eğitmeye gerek yoktur.
                    # Bu nedenle 18 eğitimden 54 değerlendirme satırı çıkar.
                    eval_start = time.perf_counter()
                    scores = quality(base.test.Revenue, p, threshold)
                    ci = bootstrap_f1(base.test.Revenue, p, threshold, settings.seed, repetitions=1000)
                    eval_total += time.perf_counter()-eval_start
                    rows.append({'fraction':fraction, 'remove_outliers':remove, 'threshold':threshold,
                                 'algorithm':name, 'train_rows':len(selected), 'test_rows':len(base.test),
                                 'excluded_rows':int(mask.sum()) if remove else 0,
                                 'encoded_features':X.shape[1], 'feature_refit_seconds':prep_seconds,
                                 'f1_ci_low':ci[0], 'f1_ci_high':ci[1], **measured, **scores})
                if progress: progress(f'{fraction:.0%}, remove={remove}, {name}')
            significance.extend([{'fraction':fraction,'remove_outliers':remove, **x}
                                 for x in paired_tests(base.test.Revenue, probabilities)])
            pd.DataFrame({'row_id':base.test.index,'actual':base.test.Revenue.to_numpy(),
                          **probabilities}).to_csv(folder/f'predictions_{fraction:.1f}_{int(remove)}.csv', index=False)
            stages.append({'fraction':fraction, 'remove_outliers':remove,
                           'transform_seconds':base.reports['transform']['tool_seconds'],
                           'filter_seconds':base.reports['filter']['tool_seconds'],
                           'features_seconds':feature_seconds, 'outliers_seconds':outlier_seconds,
                           'algorithms_seconds':fit_total, 'evaluation_seconds':eval_total,
                           'feature_refit_seconds':prep_seconds,
                           'note':'Computational tool timings; transformation/filtering performed once on full raw data.'})
    # Sonuçlar CSV, yöntem/ayar bilgileri manifest.json ve görseller ayrı dosyalardır.
    # Bu kayıtlar raporun yeniden üretilebilmesini sağlar.
    frame = pd.DataFrame(rows)
    frame.to_csv(folder/'metrics.csv', index=False)
    pd.DataFrame(stages).to_csv(folder/'tool_timings.csv', index=False)
    pd.DataFrame(significance).to_csv(folder/'significance.csv', index=False)
    write_json(folder/'manifest.json', {'settings':settings.to_dict(), 'rows':len(rows),
               'fits':18, 'threshold_evaluations':54, 'total_seconds':time.perf_counter()-total,
               'transformation':base.reports['transform'], 'filter':base.reports['filter'],
               'llm_calls':0, 'mode':'controlled computational benchmark; not an agent run',
               'dataset_source':'https://doi.org/10.24432/C5F88Q',
               'memory_method':'RSS sampled at 10ms; Python tracemalloc peak separately; process baseline included in RSS.'})
    benchmark_plots(frame, folder/'plots')
    return frame
