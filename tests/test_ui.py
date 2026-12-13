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


def test_selected_csv_replaces_previous_workflow(monkeypatch, tmp_path):
    # Önceki çalışma varken yüklenen yeni CSV'nin gerçekten yeni plana geçmesini
    # sınarız. Plan modeli bu testte çağrılmaz; veri yolu ve araç çıktısı doğrulanır.
    import pandas as pd
    from shopflow.agents import Orchestrator
    from shopflow.config import DATA_PATH, Settings
    from shopflow.workflow import Workflow
    selected = tmp_path / 'selected.csv'
    pd.read_csv(DATA_PATH).head(100).to_csv(selected, index=False)
    previous = Workflow(Settings(), tmp_path / 'previous')
    monkeypatch.setattr(Orchestrator, 'plan', lambda self, text: (self.workflow.settings, 'Plan hazır.'))
    app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=45).run()
    app.session_state.workflow = previous
    app.session_state.controller = Orchestrator(previous)
    app.session_state.selected_data = str(selected)
    app.sidebar.radio[0].set_value('İş akışı').run()
    next(button for button in app.button if button.label == 'Planı hazırla').click().run()
    assert not app.exception
    current = app.session_state.workflow
    assert current is not previous and current.settings.data_path == str(selected)
    assert not current.approved_plan and current.completed == []
    current.approve_plan()
    assert current.execute('transform')['rows_before'] == 100


def test_unfinished_rerun_does_not_present_old_results_as_current(tmp_path):
    # Yeni tur beklerken önceki turun metrikleri güncel sonuç olarak sunulmamalı.
    import pandas as pd
    from shopflow.workflow import Workflow
    previous = Workflow(folder=tmp_path / 'rerun')
    data = pd.read_csv(ROOT / 'artifacts/benchmark/metrics.csv')
    previous.results = data[(data.fraction == 1) & (data.threshold == .5) & ~data.remove_outliers].to_dict('records')
    previous.status = 'awaiting_plan_approval'
    app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=45).run()
    app.session_state.workflow = previous
    app.sidebar.radio[0].set_value('Sonuçlar').run()
    assert not app.exception
    source = next(item for item in app.selectbox if item.label == 'Sonuç kaynağı')
    assert source.options == ['Kontrollü deneyler']
