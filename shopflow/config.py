from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / 'data' / 'online_shoppers_intention.csv'
SOURCE_URL = 'https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset'
STAGES = ['transform', 'filter', 'features', 'outliers', 'algorithms', 'evaluation']
TITLES = ['Data transformation', 'Filtering and split', 'Feature extraction',
          'Outlier detection', 'Algorithm execution', 'Evaluation']
ALGORITHMS = ['Logistic Regression', 'Decision Tree', 'Random Forest']
NUMERIC = ['Administrative', 'Administrative_Duration', 'Informational',
           'Informational_Duration', 'ProductRelated', 'ProductRelated_Duration',
           'BounceRates', 'ExitRates', 'PageValues', 'SpecialDay']
CATEGORICAL = ['Month', 'OperatingSystems', 'Browser', 'Region', 'TrafficType', 'VisitorType', 'Weekend']
DURATIONS = ['Administrative_Duration', 'Informational_Duration', 'ProductRelated_Duration']

@dataclass
class Settings:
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
    llm_url: str = 'http://127.0.0.1:11434'
    llm_backend: str = 'ollama'
    timeout: int = 180

    def validate(self):
        if not 0 < self.fraction <= 1: raise ValueError('Training fraction must be in (0, 1].')
        if not 0 < self.threshold < 1: raise ValueError('Threshold must be in (0, 1).')
        if not .5 <= self.outlier_quantile < 1: raise ValueError('Outlier quantile must be in [0.5, 1).')
        if not .05 <= self.test_size <= .5: raise ValueError('Test size must be in [0.05, 0.5].')
        if not 1 <= self.tree_depth <= 40: raise ValueError('Tree depth must be between 1 and 40.')
        if not 10 <= self.forest_trees <= 500: raise ValueError('Forest size must be between 10 and 500.')
        return self

    def to_dict(self): return asdict(self)
