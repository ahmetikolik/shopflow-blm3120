"""All fitted preprocessing uses training rows only; target and row IDs never become features."""
# Ajan 1-4'ün kullanacağı veri hazırlama fonksiyonları bu dosyadadır.
# Temel ayrım: X = giriş özellikleri, y = öğrenilecek sonuç (Revenue).
# Revenue=1 satın alma var, Revenue=0 satın alma yok demektir.
import hashlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .config import CATEGORICAL, DURATIONS, NUMERIC

def load_data(path):
    # CSV'yi DataFrame'e, yani satır/sütun tablosuna çeviriyoruz.
    # Bir satır bir ziyaret oturumunu, bir sütun o oturumun bir özelliğini temsil eder.
    raw = pd.read_csv(path)
    required = NUMERIC + CATEGORICAL + ['Revenue']
    missing = sorted(set(required) - set(raw.columns))
    if missing: raise ValueError(f'Missing columns: {missing}')
    # Kopya üzerinde çalışmak, orijinal CSV'yi ve ilk okuduğumuz tabloyu korur.
    df = raw[required].copy()
    for col in NUMERIC:
        # Sayıya çevrilemeyen metinler ve sonsuz değerler NaN (eksik değer) olur.
        # Eksikleri henüz medyanla doldurmuyoruz: medyan daha sonra yalnızca
        # eğitim verisinden öğrenilmeli, test verisi bu hesaba karışmamalıdır.
        df[col] = pd.to_numeric(df[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
    # CSV'deki True/False gibi yazımları modelin kullanacağı 1/0 hedefine eşitler.
    mapping = {'true': 1, 'false': 0, '1': 1, '0': 0, '1.0': 1, '0.0': 0}
    df['Revenue'] = df['Revenue'].astype('string').str.strip().str.lower().map(mapping)
    for col in CATEGORICAL:
        # Baş/son boşlukları temizleyerek aynı kategorinin farklı yazılmasını önler.
        df[col] = df[col].astype('string').str.strip().replace('', pd.NA)
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    # Ajanın sayısal raporu gerçek tablodan çıkar. SHA-256 dosyanın parmak izi
    # gibidir; aynı veri dosyasıyla çalışılıp çalışılmadığını takip etmeye yarar.
    report = {'rows_before': len(raw), 'rows_after': len(df), 'features_before': len(raw.columns)-1,
              'features_after': len(required)-1, 'missing_cells': int(df.isna().sum().sum()),
              'source_sha256': hashlib.sha256(open(path, 'rb').read()).hexdigest()}
    return df, report

def clean_split(df, settings):
    # Boolean maske: True olan satır tutulur. Hedefi bilinmeyen oturumlar ve
    # negatif süre/sayfa sayısı içeren kayıtlar geçersiz sayılır.
    valid = df.Revenue.notna() & ~df[NUMERIC].lt(0).any(axis=1)
    for col in ['BounceRates', 'ExitRates', 'SpecialDay']:
        # Bu üç sütun orandır; bilinen değerleri 0-1 aralığında olmalıdır.
        valid &= df[col].isna() | df[col].between(0, 1)
    valid_df = df.loc[valid].copy()
    # Tamamen aynı kayıtları AYRIMDAN ÖNCE çıkarıyoruz. Aksi hâlde aynı kaydın
    # biri eğitimde, kopyası testte kalabilir ve başarı olduğundan yüksek görünür.
    duplicates = int(valid_df.duplicated().sum())
    clean = valid_df.drop_duplicates().copy()
    clean['Revenue'] = clean.Revenue.astype(int)
    if len(clean) < 50 or clean.Revenue.value_counts().min() < 5 or clean.Revenue.nunique() != 2:
        raise ValueError('Need at least 50 valid rows and 5 examples of each class.')
    # stratify=Revenue, satın alan/almayan oranlarını iki tarafta yaklaşık korur.
    # Bu veri dengesizdir: satın almayanlar çok daha fazladır.
    # Test kümesi, modelin öğrenirken görmediği oturumlarla sınanması içindir.
    train, test = train_test_split(clean, test_size=settings.test_size, random_state=settings.seed,
                                   stratify=clean.Revenue)
    train, test = train.sort_index(), test.sort_index()
    report = {'rows_before': len(df), 'invalid_removed': int((~valid).sum()),
              'duplicates_removed': duplicates, 'rows_after': len(clean),
              'train_rows': len(train), 'test_rows': len(test), 'seed': settings.seed,
              'train_positive': int(train.Revenue.sum()), 'test_positive': int(test.Revenue.sum()),
              'split_sha256': hashlib.sha256(str((train.index.tolist(), test.index.tolist())).encode()).hexdigest()}
    return train, test, report

def subset_train(train, fraction, seed):
    """Nested, stratified subsets, shared by every algorithm and outlier variant."""
    # %10/%50/%100 deneylerinde sadece eğitim miktarı değişir; test kümesi sabittir.
    # Her sınıf aynı seed ile aynı sırada karıştırılır. Böylece %10'luk seçimin
    # kayıtları %50'lik seçimin içinde de bulunur (iç içe / nested alt kümeler).
    if fraction == 1: return train.copy()
    rng = np.random.default_rng(seed)
    selected = []
    for _, group in train.groupby('Revenue', sort=True):
        # Sınıfları ayrı örneklemek, az sayıdaki satın alma örneğinin kaybolmasını önler.
        indices = rng.permutation(group.index.to_numpy())
        selected.extend(indices[:max(2, int(round(len(indices)*fraction)))])
    return train.loc[sorted(selected)].copy()

def representation(frame):
    # Hedef sütunu girdilerden çıkarılır. Revenue girişte kalsaydı model cevabı
    # doğrudan görürdü; bu, veri sızıntısı (data leakage) olurdu.
    X = frame.drop(columns='Revenue').copy()
    X['TotalDuration'] = X[DURATIONS].sum(axis=1, min_count=1)
    # İki yeni özellik üretiyoruz: toplam ziyaret süresi ve toplam ziyaret edilen sayfa.
    # min_count=1, tüm bileşenler eksikse toplamı da eksik bırakır.
    X['TotalPages'] = X[['Administrative', 'Informational', 'ProductRelated']].sum(axis=1, min_count=1)
    return X

def build_features(train, test):
    # Modellerin hepsi aynı sayısal gösterimi kullanır. Pipeline, dönüşümlerin
    # sırasını; ColumnTransformer, hangi sütun grubuna uygulanacağını belirtir.
    numeric = NUMERIC + ['TotalDuration', 'TotalPages']
    transformer = ColumnTransformer([
        # Sayısal: eksikleri eğitim medyanıyla doldur; ardından standartlaştır.
        # StandardScaler her sütunu eğitimdeki ortalama ve standart sapmaya göre ölçekler.
        ('numeric', Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
                              ('scale', StandardScaler())]), numeric),
        # Kategorik: eksikleri en sık görülen kategoriyle doldur; kategorileri 0/1
        # sütunlarına ayır. Örnek: Month_Nov=1, o oturumun kasım ayında olduğunu söyler.
        # Testte yeni kategori gelirse handle_unknown='ignore' hata yerine sıfırlar üretir.
        ('category', Pipeline([('impute', SimpleImputer(strategy='most_frequent', keep_empty_features=True)),
                               ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), CATEGORICAL)
    ], remainder='drop')
    # fit_transform: dönüşümün kurallarını eğitimde ÖĞREN ve eğitime uygula.
    # transform: öğrenilmiş aynı kuralları teste UYGULA. Teste tekrar fit yapılmaz.
    # Hocaya özellikle bu iki satır üzerinden veri sızıntısını nasıl önlediğimizi anlatın.
    X_train = transformer.fit_transform(representation(train))
    X_test = transformer.transform(representation(test))
    report = {'raw_features': len(NUMERIC+CATEGORICAL), 'engineered_features': 2,
              'encoded_features': X_train.shape[1], 'representation': 'scaled numeric + one-hot categorical',
              'train_rows': len(train), 'test_rows': len(test),
              'fit_scope': 'training only', 'feature_names': transformer.get_feature_names_out().tolist()}
    return X_train, X_test, transformer, report

def detect_outliers(train, quantile=.99):
    # Her eğitim oturumunun üç süre sütununu topluyoruz. %99 kantil, eğitim
    # sürelerinin yaklaşık %99'unun altında kaldığı sınırdır.
    duration = train[DURATIONS].sum(axis=1, min_count=1)
    cutoff = float(duration.quantile(quantile))
    # gt = greater than, yani sınırdan büyük mü? Bu fonksiyon yalnızca işaretler;
    # hangi satırların çıkarılacağına kullanıcı onayından sonra karar verilir.
    # Uzun bir ziyaret tek başına bot/hatalı kayıt kanıtı değildir. Teste dokunulmaz.
    mask = duration.gt(cutoff)
    return mask, {'method': 'training-only total-duration upper quantile', 'quantile': quantile,
                  'duration_cutoff_seconds': cutoff, 'outliers_found': int(mask.sum()),
                  'training_rows': len(train), 'test_rows_removed': 0,
                  'outlier_positive': int(train.loc[mask, 'Revenue'].sum())}
