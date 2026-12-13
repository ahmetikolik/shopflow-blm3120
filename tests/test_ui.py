from pathlib import Path
# Streamlit AppTest, üç ekranı ve sonuç seçeneğini tarayıcı açmadan kontrol eder.
# Gerçek tarayıcı ekran görüntülerini capture_ui.py ayrıca üretir.
from streamlit.testing.v1 import AppTest
from shopflow.config import ROOT

def test_three_screens_and_benchmark_controls():
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=45).run()
    assert not app.exception
    assert len(app.metric)==4
    app.sidebar.radio[0].set_value('İş akışı').run()
    assert not app.exception and app.text_area
    app.sidebar.radio[0].set_value('Sonuçlar').run()
    assert not app.exception and len(app.metric)==3
    app.toggle[0].set_value(True).run()
    assert not app.exception
    assert [x.value for x in app.metric]==['0.618','0.605','0.672']
