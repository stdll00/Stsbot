import io
from unittest.mock import Mock, call
from urllib.error import HTTPError

import pytest

from stsbot.a20 import teacher


def test_busy_teacher_server_retries_but_still_checks_digest(monkeypatch, tmp_path):
    pause = Mock()
    fetch = Mock(
        side_effect=[
            HTTPError("url", 503, "busy", {}, None),
            io.BytesIO(b"not the pinned file"),
        ]
    )
    monkeypatch.setattr(teacher.urllib.request, "urlopen", fetch)
    monkeypatch.setattr(teacher.time, "sleep", pause)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        teacher.prepare(tmp_path)
    assert fetch.call_args_list == [call(f"{teacher.BASE}/LICENSE", timeout=120)] * 2
    pause.assert_called_once_with(2)
    assert not (tmp_path / "LICENSE").exists()


@pytest.mark.parametrize("status, attempts", [(404, 1), (503, 5)])
def test_teacher_download_has_finite_retries(monkeypatch, status, attempts):
    fetch = Mock(
        side_effect=[HTTPError("url", status, "failure", {}, None) for _ in range(attempts)]
    )
    monkeypatch.setattr(teacher.urllib.request, "urlopen", fetch)
    monkeypatch.setattr(teacher.time, "sleep", Mock())
    with pytest.raises(HTTPError) as error:
        teacher._download("LICENSE")
    assert error.value.code == status
    assert fetch.call_count == attempts
