import json
# Veri hazırlığı, onay kapıları ve ölçüm fonksiyonlarının doğruluk kontrolleri.
# Test isimleri beklenen davranışı anlatır; assert yanlışsa test başarısız olur.
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from shopflow.config import DATA_PATH, Settings, STAGES
from shopflow.data import load_data, clean_split, build_features, detect_outliers, subset_train
from shopflow.metrics import quality, paired_tests
from shopflow.workflow import Workflow

@pytest.fixture
def prepared():
    frame, _ = load_data(DATA_PATH)
    return clean_split(frame, Settings())[:2]

def test_deduplication_and_no_split_overlap(prepared):
    # Hem satır kimliği hem içerik üzerinden eğitim-test arasında kopya olmadığını doğrular.
    train, test = prepared
    assert not set(train.index) & set(test.index)
    assert not set(pd.util.hash_pandas_object(train, index=False)) & set(pd.util.hash_pandas_object(test, index=False))
    assert len(train)+len(test)==12205
    assert abs(train.Revenue.mean()-test.Revenue.mean())<.002

def test_train_only_preprocessing_and_unknown_test_category(prepared):
    # Test verisini aşırı değiştirsek bile eğitimde öğrenilen ortalama değişmemeli.
    # Testte görülmeyen bir kategori de dönüştürmeyi bozmamalı.
    train,test=prepared
    _,_,first,_=build_features(train,test)
    changed=test.copy()
    changed['PageValues']=1e12
    changed['Month']='NEVER_SEEN'
    _,Xt,second,report=build_features(train,changed)
    np.testing.assert_allclose(first.named_transformers_['numeric'].named_steps['scale'].mean_,
                               second.named_transformers_['numeric'].named_steps['scale'].mean_)
    assert np.isfinite(Xt).all()
    assert not any('Revenue' in name for name in report['feature_names'])

def test_nested_subsets_and_outliers_training_only(prepared):
    train,test=prepared
    small=subset_train(train,.1,42)
    medium=subset_train(train,.5,42)
    assert set(small.index)<=set(medium.index)<=set(train.index)
    mask,report=detect_outliers(train)
    assert mask.sum()==98
    assert report['test_rows_removed']==0
    assert not set(train.index[mask])&set(test.index)

def test_approval_guards_and_untouched_source(tmp_path):
    # Onaysız işlem engellenmeli; onaylı çıkarma bile test tablosunu ve ham CSV'yi değiştirmemeli.
    original=DATA_PATH.read_bytes()
    w=Workflow(Settings(fraction=.1,forest_trees=10),tmp_path/'run')
    with pytest.raises(PermissionError): w.execute('transform')
    w.approve_plan()
    with pytest.raises(ValueError): w.execute('filter')
    for stage in STAGES[:4]: w.execute(stage)
    test_before=w.test.copy(deep=True)
    with pytest.raises(PermissionError): w.execute('algorithms')
    w.decide_outliers(True)
    w.execute('algorithms');w.execute('evaluation')
    pd.testing.assert_frame_equal(w.test,test_before)
    assert DATA_PATH.read_bytes()==original
    assert len(w.results)==3
    assert all(row['test_rows']==len(test_before) for row in w.results)
    w.rerun(threshold=.3)
    assert w.next_stage=='algorithms' and not w.approved_plan
    # A second run can retain the previously excluded rows without stale feature arrays.
    w.decide_outliers(False)
    w.approve_plan()
    w.execute('algorithms')
    assert w.X_train.shape[0]==len(w.train)

def test_metrics_and_paired_correction():
    # Küçük ve cevabı bilinen örnekle başarı ölçümlerini ve düzeltilmiş p-değerini kontrol eder.
    y=np.array([0,0,1,1])
    scores=quality(y,[.1,.4,.6,.9])
    assert scores['f1']==1 and scores['accuracy']==1
    comparisons=paired_tests(y,{'a':[.1,.4,.6,.9],'b':[.9,.4,.3,.9],'c':[.1,.1,.1,.1]})
    assert len(comparisons)==3
    assert all(x['p_holm']>=x['p_value'] for x in comparisons)

def test_reject_bad_schema_and_bad_settings(tmp_path):
    path=tmp_path/'bad.csv'
    pd.DataFrame({'x':[1,2]}).to_csv(path,index=False)
    with pytest.raises(ValueError,match='Missing columns'): load_data(path)
    with pytest.raises(ValueError): Settings(threshold=2).validate()
