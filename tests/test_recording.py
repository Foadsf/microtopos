"""Recordings: manifest validation (AP-6) and a failed final manifest write (AP-7)."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from microtopos.recording import RecordingWriter, load_manifest


def _recording(tmp_path, entries, name="rec"):
    rec = tmp_path / name
    rec.mkdir(exist_ok=True)
    cv2.imwrite(str(rec / "000000.jpg"), np.zeros((4, 4, 3), np.uint8))
    (tmp_path / "outside.jpg").write_bytes(b"not a frame")
    meta = {"format": "microtopos-recording", "version": 2, "mode": "mjpeg-raw", "complete": True,
            "frames": entries}
    (rec / "frames.json").write_text(json.dumps(meta), encoding="utf-8")
    return rec


def test_load_manifest_refuses_a_frame_outside_the_folder(tmp_path):
    with pytest.raises(ValueError, match="escapes the recording folder"):
        load_manifest(_recording(tmp_path, [{"file": "../outside.jpg", "seq": 0, "t": 0.0}]))
    with pytest.raises(ValueError, match="escapes the recording folder"):
        load_manifest(_recording(tmp_path, [{"file": "/etc/passwd", "seq": 0, "t": 0.0}]))


def test_load_manifest_refuses_a_non_frame_suffix(tmp_path):
    with pytest.raises(ValueError, match="not a .jpg/.png frame"):
        load_manifest(_recording(tmp_path, [{"file": "frames.json", "seq": 0, "t": 0.0}]))


@pytest.mark.parametrize("entry", [[{"file": "000000.jpg"}],  # no 't'
                         [{"seq": 0, "t": 0.0}],  # no 'file'
                         ["000000.jpg"],  # not an object
                         [{"file": 7, "seq": 0, "t": 0.0}]])  # 'file' is not a name
def test_load_manifest_rejects_malformed_entries_with_value_error(tmp_path, entry):
    with pytest.raises(ValueError):
        load_manifest(_recording(tmp_path, entry))


@pytest.mark.characterization("a valid manifest already loaded on main; this pins that the new validation "
                              "does not reject it")
def test_load_manifest_accepts_the_frames_it_wrote(tmp_path):
    rec = _recording(tmp_path, [{"file": "000000.jpg", "seq": 3, "t": 1.25}])
    m = load_manifest(rec)
    assert [p.name for p in m.files] == ["000000.jpg"] and m.stamps == [1.25] and m.seqs == [3]


def test_close_records_a_failed_final_manifest_write_instead_of_raising(tmp_path, monkeypatch):
    """Disk-full on the final manifest write: close() returns the frame count, sets error, marks the recording
    incomplete — it must not escape stop_recording()/record.main's finally block."""
    rec = tmp_path / "rec"
    w = RecordingWriter(rec)
    w.add(np.zeros((4, 4, 3), np.uint8), 0, 0.0)
    assert w.n == 1

    def _boom(self):
        raise OSError("No space left on device")

    monkeypatch.setattr(RecordingWriter, "_write_manifest", _boom)
    assert w.close() == 1
    assert w.closed and w.error and "final manifest" in w.error
    assert w.meta["complete"] is False
    # and a second close is a no-op, not a second failure
    assert w.close() == 1
