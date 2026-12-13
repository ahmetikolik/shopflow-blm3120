from dataclasses import asdict, dataclass
from pathlib import Path

# Ortak ayarlar burada toplanır. Arayüz, ajanlar ve deneyler aynı değerleri kullanır.
# ROOT bu dosyanın iki üstündeki proje klasörüdür; programı başka bir klasörden
# başlatsak bile veri ve çıktı yollarını doğru bulmamızı sağlar.
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / 'data' / 'online_shoppers_intention.csv'
SOURCE_URL = 'https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset'
# Liste sırası aynı zamanda izin verilen çalışma sırasıdır. Örneğin features,
# filter tamamlanmadan çalıştırılamaz. TITLES bu aşamaların ekrandaki adlarıdır.
STAGES = ['transform', 'filter', 'features', 'outliers', 'algorithms', 'evaluation']
TITLES = ['Data transformation', 'Filtering and split', 'Feature extraction',
          'Outlier detection', 'Algorithm execution', 'Evaluation']
ALGORITHMS = ['Logistic Regression', 'Decision Tree', 'Random Forest']
# Sayısal sütunlarda süre, sayfa sayısı ve oran gibi büyüklükler bulunur.
NUMERIC = ['Administrative', 'Administrative_Duration', 'Informational',
           'Informational_Duration', 'ProductRelated', 'ProductRelated_Duration',
           'BounceRates', 'ExitRates', 'PageValues', 'SpecialDay']
# Browser=2 bir tarayıcı kodudur; Browser=1'in iki katı anlamına gelmez.
# Bu nedenle bu kodları kategorik kabul edip one-hot encoding uyguluyoruz.
CATEGORICAL = ['Month', 'OperatingSystems', 'Browser', 'Region', 'TrafficType', 'VisitorType', 'Weekend']
DURATIONS = ['Administrative_Duration', 'Informational_Duration', 'ProductRelated_Duration']

@dataclass
class Settings:
    # dataclass, bu alanları saklayan bir ayar nesnesi oluşturur.
    # seed=42 rastgele seçimleri tekrar üretmek içindir; 42'nin özel bir ML anlamı yoktur.
    # test_size=.2: verinin %20'si test; fraction=1.: eğitimin tamamını kullan.
    # threshold=.5: satın alma olasılığı en az 0.5 olan kaydı pozitif say.
    # outlier_quantile=.99: eğitimde toplam süresi %99'luk sınırı aşanları işaretle.
    data_path: str = str(DATA_PATH)
    seed: int = 42
    test_size: float = .2
    fraction: float = 1.
    threshold: float = .5
    outlier_quantile: float = .99
    remove_outliers: bool = False
    tree_depth: int = 8
    forest_trees: int = 120
    model: str = 'qwen2.5:3b'
    # Bu model ajanların karar verdiği dil modelidir. Satın almayı tahmin eden
    # Logistic Regression / Decision Tree / Random Forest, metrics.py içinde kurulur.
    llm_url: str = 'http://127.0.0.1:11434'
    llm_backend: str = 'ollama'
    timeout: int = 180

    def validate(self):
        # Arayüzden veya LLM'den gelen ayarların geçerli aralıkta olmasını zorunlu
        # tutuyoruz. Yanlış bir plan, veri işlemleri başlamadan burada durdurulur.
        if not 0 < self.fraction <= 1: raise ValueError('Training fraction must be in (0, 1].')
        if not 0 < self.threshold < 1: raise ValueError('Threshold must be in (0, 1).')
        if not .5 <= self.outlier_quantile < 1: raise ValueError('Outlier quantile must be in [0.5, 1).')
        if not .05 <= self.test_size <= .5: raise ValueError('Test size must be in [0.05, 0.5].')
        if not 1 <= self.tree_depth <= 40: raise ValueError('Tree depth must be between 1 and 40.')
        if not 10 <= self.forest_trees <= 500: raise ValueError('Forest size must be between 10 and 500.')
        return self

    # Ayar nesnesini JSON'a yazılabilen normal bir Python sözlüğüne çevirir.
    def to_dict(self): return asdict(self)
