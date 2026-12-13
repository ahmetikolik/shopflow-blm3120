"""Windows dosya kilidinde atomik durum kaydının korunmasını sınar."""
import json
from pathlib import Path

import pytest

from shopflow.storage import write_json


def test_transient_reader_lock_retries_without_partial_state(monkeypatch, tmp_path):
    target = tmp_path / 'state.json'
    target.write_text('{"version": 1}', encoding='utf-8')
    original_replace = Path.replace
    calls = []

    def locked_once(source, destination):
        calls.append(source)
        if len(calls) == 1:
            # Değiştirme engellendiğinde önceki kayıt hâlâ tam okunabilmelidir.
            assert json.loads(target.read_text()) == {'version': 1}
            raise PermissionError('Simulated Windows reader lock')
        return original_replace(source, destination)

    monkeypatch.setattr(Path, 'replace', locked_once)
    monkeypatch.setattr('shopflow.storage.time.sleep', lambda _: None)
    write_json(target, {'version': 2, 'message': 'Kayıt tamam'})
    assert len(calls) == 2
    assert json.loads(target.read_text(encoding='utf-8')) == {'version': 2, 'message': 'Kayıt tamam'}
    assert not list(tmp_path.glob('*.tmp'))


def test_permanent_write_lock_is_reported_and_old_state_survives(monkeypatch, tmp_path):
    target = tmp_path / 'state.json'
    target.write_text('{"version": 1}', encoding='utf-8')

    def always_locked(source, destination):
        raise PermissionError('Simulated permanent lock')

    monkeypatch.setattr(Path, 'replace', always_locked)
    monkeypatch.setattr('shopflow.storage.time.sleep', lambda _: None)
    with pytest.raises(PermissionError, match='permanent lock'):
        write_json(target, {'version': 2})
    assert json.loads(target.read_text()) == {'version': 1}
    assert not list(tmp_path.glob('*.tmp'))
