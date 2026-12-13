"""Pure data-science tools. This module never contacts an LLM."""
# Bu sınıf çalışmanın ortak hafızasıdır: veri, modeller, raporlar ve onaylar burada tutulur.
# agents.py kimin hangi işi yapacağına karar verir; bu dosya o işin gerçek hesabını yapar.
import json
import time
import uuid
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from .config import ROOT, Settings, STAGES
from .data import load_data, clean_split, subset_train, build_features, detect_outliers
from .metrics import estimators, measured_fit, quality, bootstrap_f1, paired_tests
from .storage import EventLog, write_json

class Workflow:
    def __init__(self, settings=None, folder=None):
        # Her çalışmaya ayrı klasör açılır. Böylece önceki sonuçların üzerine yazılmadan
        # raporları, satır kimliklerini ve günlükleri sonradan inceleyebiliriz.
        self.settings = (settings or Settings()).validate()
        self.folder = Path(folder or ROOT/'artifacts'/'runs'/
                           (datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]))
        self.folder.mkdir(parents=True, exist_ok=True)
        self.log = EventLog(self.folder)
        # reports: tamamlanan aşamaların sayısal çıktıları.
        # completed: başarıyla biten aşamaların sıralı listesi.
        # approved_plan / outlier_decision: kullanıcının iki ayrı kararını saklar.
        self.reports = {}
        self.completed = []
        self.approved_plan = False
        self.outlier_decision = None
        self.status = 'awaiting_plan_approval'
        self.error = None
        self.probabilities = {}
        self.models = {}
        self.results = []
        self.save()

    def save(self):
        # Arayüzün ve sonradan inceleyen kişinin okuyacağı çalışma özetini diske yazar.
        # Model nesneleri burada JSON'a konmaz; eğitim sonunda ayrı joblib dosyasına gider.
        write_json(self.folder/'state.json', {'settings': self.settings.to_dict(), 'reports': self.reports,
                   'completed': self.completed, 'approved_plan': self.approved_plan,
                   'outlier_decision': self.outlier_decision, 'status': self.status, 'error': self.error})

    def approve_plan(self):
        # Kullanıcı planı onaylayınca çağrılır. Onayı olay günlüğüne de kaydederiz.
        self.approved_plan = True
        self.status = 'ready'
        self.log.emit('user_approval', decision='approve_plan', settings=self.settings.to_dict())
        self.save()

    def decide_outliers(self, remove):
        # Önce tespit yapılmalıdır. Bu metot kararı kaydeder; satırları burada silmez.
        # Eğitim kopyasındaki çıkarma, _algorithms içinde bu karara göre uygulanır.
        if 'outliers' not in self.completed: raise ValueError('Run outlier detection first.')
        self.outlier_decision = 'remove' if remove else 'keep'
        self.settings.remove_outliers = bool(remove)
        self.status = 'ready'
        self.log.emit('user_approval', decision=self.outlier_decision,
                      affected_rows=self.reports['outliers']['outliers_found'])
        self.save()

    @property
    def next_stage(self):
        # Örnek: completed içinde ilk 2 aşama varsa STAGES[2], yani features sıradadır.
        # Bütün aşamalar bitince None dönmesi, çalıştırma döngüsünü sonlandırır.
        return STAGES[len(self.completed)] if len(self.completed) < len(STAGES) else None

    def execute(self, stage):
        # LLM doğru sıralamayı önerse de bunu Python tarafında ayrıca zorunlu kılıyoruz.
        # Onaysız başlatma, aşama atlama ve aykırı değer kararını atlama burada engellenir.
        if not self.approved_plan: raise PermissionError('The user must approve the plan.')
        if stage != self.next_stage: raise ValueError(f'Expected {self.next_stage}; got {stage}.')
        if stage == 'algorithms' and self.outlier_decision is None:
            raise PermissionError('The user must decide whether to exclude detected outliers.')
        self.status = 'running:'+stage
        self.save()
        self.log.emit('tool_started', stage, settings=self.settings.to_dict())
        start = time.perf_counter()
        try:
            # getattr, aşama adına karşılık gelen metodu bulur.
            # Örneğin stage='filter' için self._filter() çalışır.
            report = getattr(self, '_'+stage)()
            report['tool_seconds'] = time.perf_counter()-start
            self.reports[stage] = report
            # Aşama ancak gerçek hesaplama başarıyla döndükten sonra tamamlananlara eklenir.
            self.completed.append(stage)
            self.status = ('awaiting_outlier_approval' if stage == 'outliers' else
                           'finished' if stage == 'evaluation' else 'ready')
            write_json(self.folder/f'{stage}_report.json', report)
            self.log.emit('tool_report', stage, report=report)
            self.error = None
            self.save()
            return report
        except Exception as exc:
            # Hata, sessizce başarıya çevrilmez. Mesaj hem ekrana aktarılır hem kaydedilir.
            self.error = f'{type(exc).__name__}: {exc}'
            self.status = 'error'
            self.log.emit('tool_error', stage, error=self.error)
            self.save()
            raise

    def _transform(self):
        # Ajan 1: CSV'yi yükle, sütun türlerini düzelt ve gerçek boyutları raporla.
        self.frame, report = load_data(self.settings.data_path)
        return report

    def _filter(self):
        # Ajan 2: geçersiz/tekrarlı satırları temizle; sabit eğitim/test ayrımını oluştur.
        # full_train tüm eğitim havuzu, train ise bu deneyde seçilen %10/%50/%100 kısmıdır.
        train, self.test, report = clean_split(self.frame, self.settings)
        self.full_train = train
        self.train = subset_train(train, self.settings.fraction, self.settings.seed)
        report['selected_training_rows'] = len(self.train)
        report['training_fraction'] = self.settings.fraction
        # Kimlikler özellik olarak modele verilmez. Hangi kayıt nerede kullanıldı sorusunu
        # yanıtlamak ve aynı ayrımı kontrol edebilmek için ayrıca dosyaya kaydedilir.
        pd.DataFrame({'row_id': self.full_train.index, 'split': 'train'}).to_csv(self.folder/'train_ids.csv', index=False)
        pd.DataFrame({'row_id': self.test.index, 'split': 'test'}).to_csv(self.folder/'test_ids.csv', index=False)
        return report

    def _features(self):
        # Ajan 3: kategorik/sayısal veriden üç modelin kullanabileceği X matrislerini hazırla.
        self.X_train, self.X_test, self.preprocessor, report = build_features(self.train, self.test)
        return report

    def _outliers(self):
        # Ajan 4: aşırı uzun eğitim oturumlarını işaretle. Henüz satır çıkarılmaz.
        self.outlier_mask, report = detect_outliers(self.train, self.settings.outlier_quantile)
        pd.DataFrame({'row_id': self.train.index[self.outlier_mask]}).to_csv(self.folder/'outlier_ids.csv', index=False)
        return report

    def _algorithms(self):
        # Ajan 5: kullanıcı onayladıysa maskenin False olduğu eğitim satırlarını tut.
        # ~ işareti boolean maskeyi ters çevirir. Test kümesi her iki durumda da aynıdır.
        fit_train = self.train.loc[~self.outlier_mask] if self.settings.remove_outliers else self.train
        refit_start = time.perf_counter()
        # Refit after approved exclusions so excluded rows cannot affect preprocessing.
        # Seçilen eğitim satırları değişmiş olabilir. Doldurma/ölçekleme kurallarını
        # tekrar bu satırlarda öğreniriz; çıkarılan oturumlar kuralları etkileyemez.
        self.X_train, self.X_test, self.preprocessor, self.refit_report = build_features(fit_train, self.test)
        refit_seconds = time.perf_counter()-refit_start
        self.probabilities, self.models, rows = {}, {}, []
        y_train = fit_train.Revenue.to_numpy()
        for name, model in estimators(self.settings).items():
            # Üç model de aynı X_train, y_train ve X_test ile çalışır; karşılaştırma adildir.
            probabilities, timings = measured_fit(model, self.X_train, y_train, self.X_test)
            self.probabilities[name] = probabilities
            self.models[name] = model
            row = {'algorithm': name, **timings, 'train_rows': len(fit_train),
                   'test_rows': len(self.test), 'parameters': model.get_params()}
            rows.append(row)
            self.log.emit('model_completed', 'algorithms', report=row)
        self.model_timings = rows
        # Öğrenilmiş dönüşümleri modelle birlikte saklarız. Gelecekte yeni veri tahmini
        # yapılırken de eğitimde öğrenilen aynı dönüşümlerin uygulanması gerekir.
        joblib.dump({'models': self.models, 'preprocessor': self.preprocessor,
                     'settings': self.settings.to_dict()}, self.folder/'trained_models.joblib')
        prediction_frame = pd.DataFrame({'row_id': self.test.index, 'actual': self.test.Revenue.to_numpy(),
                                         **self.probabilities})
        prediction_frame.to_csv(self.folder/'predictions.csv', index=False)
        return {'models': rows, 'excluded_training_rows': len(self.train)-len(fit_train),
                'preprocessor_refit_seconds': refit_seconds, 'test_untouched': True}

    def _evaluation(self):
        # Ajan 6: daha önce modele gösterilmeyen test cevaplarıyla tahminleri karşılaştır.
        # Eğitimde bu cevaplar kullanılmadı; şimdi gerçek performansı ölçmek için kullanılır.
        self.results = []
        y = self.test.Revenue.to_numpy()
        for row in self.model_timings:
            name = row['algorithm']
            ci = bootstrap_f1(y, self.probabilities[name], self.settings.threshold, self.settings.seed)
            # | operatörü sözlükleri birleştirir: süreler + başarı ölçümleri + deney ayarları.
            self.results.append({k: v for k, v in row.items() if k != 'parameters'} |
                quality(y, self.probabilities[name], self.settings.threshold) |
                {'f1_ci_low': ci[0], 'f1_ci_high': ci[1], 'threshold': self.settings.threshold,
                 'fraction': self.settings.fraction, 'remove_outliers': self.settings.remove_outliers})
        self.significance = paired_tests(y, self.probabilities, self.settings.threshold)
        pd.DataFrame(self.results).to_csv(self.folder/'metrics.csv', index=False)
        pd.DataFrame(self.significance).to_csv(self.folder/'significance.csv', index=False)
        # Herkese 'satın almaz' deseydik ulaşacağımız doğruluk, basit karşılaştırma tabanıdır.
        # Yüksek accuracy'nin dengesiz veride tek başına yeterli olmadığını gösterir.
        majority_accuracy = float((y == 0).mean())
        return {'metrics': self.results, 'paired_mcnemar_holm': self.significance,
                'majority_baseline_accuracy': majority_accuracy,
                'best_observed_f1': max(self.results, key=lambda x: x['f1'])['algorithm'],
                'caution': 'Hold-out comparisons are descriptive; do not select a deployment threshold on test labels.'}

    def rerun(self, threshold=None, tree_depth=None, fraction=None):
        # Önceki hazırlığı kullanarak istenen yerden yeniden başlama.
        # Python indeksleri 0'dan başlar: earliest=4, beşinci ajanla devam etmek demektir.
        if not self.completed: raise ValueError('Run a workflow first.')
        earliest = 4
        if threshold is not None: self.settings.threshold = float(threshold)
        if tree_depth is not None: self.settings.tree_depth = int(tree_depth)
        if fraction is not None and fraction != self.settings.fraction:
            # Eğitim miktarı değişirse özellikleri ve aykırı değerleri de yenilemek gerekir.
            # Tam eğitim/test ayrımı korunur; seçilen eğitim alt kümesi yeniden belirlenir.
            self.settings.fraction = float(fraction)
            self.train = subset_train(self.full_train, self.settings.fraction, self.settings.seed)
            earliest = 2
            self.outlier_decision = None
        self.settings.validate()
        # Last two agents rerun even for a threshold-only request, as in the assignment example.
        # Tekrar çalışacak aşamaları tamamlandı listesinden ve eski raporlardan çıkarırız.
        # Yeni plan için yeniden onay alınır; eski sonuç otomatik olarak yeni sonuç sayılmaz.
        self.completed = STAGES[:earliest]
        self.reports = {k: v for k, v in self.reports.items() if k in self.completed}
        self.status = 'awaiting_plan_approval'
        self.approved_plan = False
        self.log.emit('rerun_requested', settings=self.settings.to_dict(), resume_stage=self.next_stage)
        self.save()
