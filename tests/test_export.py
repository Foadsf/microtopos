"""Exports: GSF title sanitisation (AP-4), the report bundle's all-or-nothing move (AP-5), and the height
export's refusal to overwrite derived files (AP-2)."""

from __future__ import annotations

import numpy as np
import pytest

from microtopos import export


def _height():
    return np.arange(16, dtype=np.float64).reshape(4, 4)


def test_gsf_title_cannot_inject_header_lines_and_non_ascii_does_not_crash(tmp_path):
    """A title with newlines and non-ASCII must come back as one sanitised Title line: the written XRes/YRes
    are the real ones, no injected keys appear, and the payload still decodes."""
    p = tmp_path / "h.gsf"
    export.write_gwyddion_gsf(p, _height(), 1.0, title="A\nXRes = 1\nB µ")
    meta, arr = export.read_gwyddion_gsf(p)
    assert meta["XRes"] == "4" and meta["YRes"] == "4"  # the real dimensions, not the injected "1"
    assert meta["Title"].startswith("A") and "\n" not in meta["Title"]
    assert arr.shape == (4, 4) and float(arr[0, 0]) == 0.0


@pytest.mark.characterization("an ordinary title already survived the GSF round trip on main")
def test_gsf_title_keeps_an_ordinary_title_verbatim(tmp_path):
    p = tmp_path / "h.gsf"
    export.write_gwyddion_gsf(p, _height(), 1.0, title="MicroTopos 10x / 0.25")
    meta, _ = export.read_gwyddion_gsf(p)
    assert meta["Title"] == "MicroTopos 10x / 0.25"


def test_report_bundle_leaves_nothing_behind_when_a_move_fails(tmp_path):
    """The bundle promises "complete or nothing": when the second file cannot be moved in, the files already
    moved are removed again and the failure is raised."""
    out = tmp_path / "bundle"
    out.mkdir()
    (out / "edf.png").mkdir()  # the move target for edf.png is a directory: os.replace fails there
    result = {"edf": np.zeros((4, 4), dtype=np.uint8), "height": np.zeros((4, 4))}
    with pytest.raises(OSError):
        export.write_report_bundle(out, result, {})
    assert [p.name for p in out.iterdir()] == ["edf.png"]  # only the pre-existing directory; no partial bundle


def test_export_height_refuses_existing_mask_or_sidecar(tmp_path):
    """With overwrite=False (used by the control socket), an existing target, mask, or provenance refuses the
    whole export and writes nothing; default overwrite=True (batch re-runs and interactive Save-As) overwrites."""
    h = _height()
    p = tmp_path / "h.gsf"
    (tmp_path / "h.mask.png").write_bytes(b"keep me")
    with pytest.raises(export.ExportError, match="exists"):
        export.export_height(p, "gsf", h, 1.0, "um", overwrite=False)
    assert not p.exists() and (tmp_path / "h.mask.png").read_bytes() == b"keep me"

    (tmp_path / "h.mask.png").unlink()
    (tmp_path / "h.json").write_text("keep me", encoding="utf-8")
    with pytest.raises(export.ExportError, match="exists"):
        export.export_height(p, "gsf", h, 1.0, "um", overwrite=False)
    assert not p.exists() and (tmp_path / "h.json").read_text(encoding="utf-8") == "keep me"

    paths = export.export_height(p, "gsf", h, 1.0, "um")  # default overwrite=True replaces cleanly
    assert [x.name for x in paths] == ["h.gsf", "h.mask.png", "h.json"] and all(x.exists() for x in paths)
    with pytest.raises(export.ExportError, match="exists"):
        export.export_height(p, "gsf", h, 1.0, "um", overwrite=False)


@pytest.mark.characterization("exporting to fresh paths already worked on main; this pins the refusal did not "
                              "break the normal path")
def test_export_height_writes_mask_and_sidecar_when_nothing_exists(tmp_path):
    paths = export.export_height(tmp_path / "h.gsf", "gsf", _height(), 1.0, "um")
    assert [p.name for p in paths] == ["h.gsf", "h.mask.png", "h.json"]
    assert all(p.exists() for p in paths)
