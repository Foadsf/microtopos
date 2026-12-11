"""Entry points: --selftest/--batch must exit, never fall through to the GUI (AP-1); the benchmark CLI must
reject malformed --size/--reps as usage errors (AP-16)."""

from __future__ import annotations

import sys

import pytest

from microtopos import app as app_mod
from microtopos import backend


def test_selftest_and_batch_return_instead_of_opening_the_gui(monkeypatch):
    """A sub-command that returns normally (rather than raising SystemExit itself) must not reach QApplication:
    the help text promises "--selftest ... and exit". On the base both fall through to the GUI."""
    called = []
    monkeypatch.setattr("microtopos.selftest.main", lambda argv: called.append(("selftest", argv)))
    monkeypatch.setattr("microtopos.batch.main", lambda argv: called.append(("batch", argv)))
    monkeypatch.setattr("microtopos.logs.setup_from_args", lambda *a, **k: None)  # no log files from this test
    monkeypatch.setattr(sys, "argv", ["microtopos", "--selftest", "--quick"])

    def _no_gui(*a, **k):
        raise AssertionError("the GUI was reached after --selftest returned")

    monkeypatch.setattr("PySide6.QtWidgets.QApplication", _no_gui)
    app_mod.main()
    assert called == [("selftest", ["--quick"])]

    monkeypatch.setattr(sys, "argv", ["microtopos", "--batch", "rec", "out"])
    app_mod.main()
    assert called == [("selftest", ["--quick"]), ("batch", ["rec", "out"])]


@pytest.mark.parametrize("argv", [["--size", "960"], ["--size", "axb"], ["--size", "960x540x2"],
                                  ["--size", "0x540"],
                                  pytest.param(["--size", "-4x100"], marks=pytest.mark.characterization(
                                      "argparse already rejects a value that looks like an option on main")),
                                  ["--reps", "0"], ["--reps", "-1"],
                                  pytest.param(["--reps", "1.5"], marks=pytest.mark.characterization(
                                      "argparse's int() already rejects a non-integer on main"))])
def test_bench_rejects_a_malformed_size_or_reps_as_a_usage_error(argv):
    """Bad --size/--reps is exit 2 with a usage message, not a bare ValueError traceback (and --reps 0 must
    never reach the median of an empty list)."""
    with pytest.raises(SystemExit) as exc:
        backend.main(argv)
    assert exc.value.code == 2


def test_bench_size_parser_accepts_width_x_height():
    assert backend._size("960x540") == (960, 540)
    assert backend._size("1920X1080") == (1920, 1080)
    assert backend._reps("3") == 3
