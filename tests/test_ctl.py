"""microtopos-ctl (AP-3): a malformed `raw` request exits 2 with a message, not a traceback."""

from __future__ import annotations

import pytest

from microtopos import ctl


def test_raw_with_malformed_json_exits_2_without_a_traceback(capsys):
    with pytest.raises(SystemExit) as exc:
        ctl.main(["raw", "not json"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "no answer" in err
    assert "Traceback" not in err


@pytest.mark.characterization("a request no window answers already exited 2 on main")
def test_raw_with_a_valid_request_that_no_window_answers_exits_2(capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    with pytest.raises(SystemExit) as exc:
        ctl.main(["raw", '{"cmd": "status"}'])
    assert exc.value.code == 2
    assert "no answer" in capsys.readouterr().err


def test_readline_with_timeout_returns_the_line_and_times_out():
    import io
    import time

    class _Slow:
        def readline(self):
            time.sleep(5)
            return b"too late\n"

    with pytest.raises(TimeoutError, match="no reply within 0.1 s"):
        ctl._readline_with_timeout(_Slow(), 0.1)
    assert ctl._readline_with_timeout(io.BytesIO(b"ok\n"), 1.0) == b"ok\n"
