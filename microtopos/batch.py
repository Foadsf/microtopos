"""Deterministic offline reconstruction of a recording: every frame, in order, independent of playback speed.

    uv run microtopos-batch RECORDING OUTDIR [--objective "10x / 0.25"] [--z-um-per-frame 0.5 --direction up]
                            [--objectives objectives.json]
    uv run microtopos-batch RECORDING OUTDIR --stepped 20 --direction up     # one stepped sweep, 20 µm per step

--objective takes any name in your objective list (the one edited in the GUI's step 2, objectives.json in the
data folder) or in a file given with --objectives; `--list-objectives` prints them.

Runs the same live engine as the GUI, synchronously, over every frame of the manifest (no frame is skipped),
reconstructs each detected focus sweep and writes OUTDIR/sweep-NN/ (report bundle and height exports) plus
OUTDIR/batch.json (inputs, manifest checksum, parameters, one entry per sweep). The same recording and
parameters give the same results.

With --stepped STEP_UM the whole recording is one stepped hand sweep (zstack.reconstruct_stepped): the knob was turned
by the same amount, released and turned again; each pause is one z position STEP_UM apart. Written to OUTDIR/sweep-01.

Field curvature: --save-field-curvature REF.json measures it from a recording of a flat, textured surface;
--field-curvature REF.json subtracts it from the heights of another recording made with the same objective and camera
mode (the calibration.json of the program's data folder is accepted too). Both need heights in µm and a --direction. A
reference that does not fit the recording stops the run: nothing is reconstructed without it silently.

Heights are measured on the same channel as in the window: green for recordings of a raw-Bayer camera, luma otherwise.
The log goes to the MicroTopos log file (--debug, --log-level, --log-file; microtopos.logs).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from . import __version__, export, logs, units, zstack
from .calibration import (
    CalibrationStore,
    ObjectiveCalibration,
    field_curvature_for,
    focus_signal,
    native_focus_channel,
    today,
)
from .fieldcurvature import FieldCurvature, FieldCurvatureError, measure
from .live import LiveEngine
from .objectives import ObjectiveError, ObjectiveSet, default_data_dir, load_set, resolve
from .recording import decode, load_manifest


def load_field_curvature(path: str | Path, objective: str, shape: tuple[int, int], channel: str,
                         oriented: bool) -> FieldCurvature:
    """The reference for this recording from a file written by --save-field-curvature, or from a calibration.json.
    Raises FieldCurvatureError when the file holds none that applies to heights in µm of these frames."""
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise FieldCurvatureError(f"--field-curvature {path}: {e}") from None
    if isinstance(d, dict) and "format" in d:
        ref = FieldCurvature.from_json(d)
    else:
        entry = d.get(objective) if isinstance(d, dict) else None
        stored = entry.get("field_curvature") if isinstance(entry, dict) else None
        ref = field_curvature_for(ObjectiveCalibration(objective, field_curvature=stored or {}), shape, channel)
        if ref is None:
            raise FieldCurvatureError(f"--field-curvature {path}: no field curvature stored for {objective}")
    why = ref.refusal(objective, shape, channel, units.UM, oriented)
    if why:
        raise FieldCurvatureError(f"--field-curvature {path} does not apply: {why}")
    return ref


def save_field_curvature(path: str | Path, results: list[dict], dof_um: float) -> FieldCurvature:
    """Measure the reference from the one reconstructed sweep of a flat surface and write it to `path`."""
    if len(results) != 1:
        raise FieldCurvatureError("--save-field-curvature needs a recording with exactly one sweep of the flat "
                                  f"surface; {len(results)} were reconstructed")
    ref = measure(results[0], dof_um, today())
    Path(path).write_text(json.dumps(ref.to_json(), indent=1), encoding="utf-8")
    return ref


def run_batch(recording: str | Path, outdir: str | Path, objective: str = "10x / 0.25",
              z_um_per_frame: float | None = None, direction: int | None = None,
              lateral_um_per_px_full: float | None = None, settings: zstack.ZSettings | None = None,
              log=print, objset: ObjectiveSet | None = None, field_curvature: str | Path | None = None,
              save_curvature: str | Path | None = None) -> dict:
    obj = resolve(objective, objset=objset)  # ObjectiveError (a clear message) for a name not in the list
    man = load_manifest(recording)
    store = CalibrationStore(None)  # nothing is read from or written to the user's calibration
    if lateral_um_per_px_full:
        store.get(obj).lateral_um_per_px_full = lateral_um_per_px_full
    eng = LiveEngine(store, obj)
    eng.sync_callbacks = True
    eng.focus_channel = channel = native_focus_channel(man.meta.get("readback"))
    caps = []
    eng.on_sweep = caps.append
    corrupt = 0
    for f, ts, seq in zip(man.files, man.stamps, man.seqs):
        img = decode(f)
        if img is None:
            corrupt += 1
            continue
        eng.process_frame(img, ts, seq, jpeg=f if f.suffix.lower() == ".jpg" else None)  # as the live replay does
    eng.flush()
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    st = settings or zstack.ZSettings(workers=1)  # one worker: identical results on every run
    sweeps, results, ref = [], [], None
    k = 0
    for cap in caps:
        if not cap.usable:
            log(f"ignored incomplete focus movement ({len(cap.frames)} frames, {cap.completeness:.0%} completeness)")
            continue
        k += 1
        cal = store.get(obj)
        um = cal.um_per_px(cap.shape[1], obj, cap.shape[0])
        unit = units.UM if z_um_per_frame else units.FRAMES
        entry = {"index": k, "frames": len(cap.frames), "completeness": cap.completeness,
                 "seq_first": cap.seqs[0] if cap.seqs else None, "seq_last": cap.seqs[-1] if cap.seqs else None}
        if field_curvature and ref is None:
            ref = load_field_curvature(field_curvature, obj.name, cap.shape, channel, direction is not None)
        try:
            r = zstack.reconstruct(cap.frames, None, obj, um, unit, z_um_per_frame, st,
                                   sample_pos=np.asarray(cap.seqs, float), z_sign=direction, field_curvature=ref,
                                   focus_channel=channel)
        except (ValueError, MemoryError) as e:
            entry["error"] = str(e)
            sweeps.append(entry)
            log(f"sweep {k}: not reconstructed: {e}")
            continue
        r.update(z_status="ESTIMATED" if z_um_per_frame else "NOMINAL",
                 lateral_status=cal.lateral_status_for(cap.shape[1], cap.shape[0]).value)
        if z_um_per_frame:
            # A value typed on the command line is stated, not measured against a reference for this
            # data: ESTIMATED, never CALIBRATED (calibration.py; run_stepped does the same).
            r["z_source"] = (f"hand sweep, {z_um_per_frame:g} µm per frame "
                             "(--z-um-per-frame, as stated)")
        d = out / f"sweep-{k:02d}"
        export.write_report_bundle(d, r, {"microtopos": __version__})
        export.export_height(d / "height.tif", "tif", r["sl_surface"], r["um_per_px"], r["z_unit"])
        entry.update({k2: r.get(k2) for k2 in ("frames_used", "valid_fraction", "z_unit", "z_orientation", "Sq",
                                               "Sa", "Sz")})
        entry["folder"] = d.name
        sweeps.append(entry)
        results.append(r)
        log(f"sweep {k}: {r['frames_used']} frames, {r['valid_fraction']:.0%} valid, Sq {r.get('Sq')}")
    summary = {"microtopos": __version__, "recording": str(Path(recording).resolve()),
               "manifest_sha256": hashlib.sha256((Path(recording) / "frames.json").read_bytes()).hexdigest(),
               "frames": len(man.files), "corrupt_frames": corrupt, "manifest_warnings": man.warnings,
               "objective": objective, "objective_spec": obj.to_dict(), "z_um_per_frame": z_um_per_frame, "direction": direction,
               "lateral_um_per_px_full": lateral_um_per_px_full, "proc_width": st.proc_width, "measure": st.measure,
               "engine_errors": eng.errors, "sweeps": sweeps, "focus_channel": channel,
               "field_curvature": ref.to_json() if ref else None,
               "ok": sum("error" not in x for x in sweeps)}
    (out / "batch.json").write_text(json.dumps(export._jsonable(summary), indent=1, allow_nan=False),
                                    encoding="utf-8")
    if save_curvature:
        log(f"field curvature: {save_field_curvature(save_curvature, results, obj.dof_um).describe()}")
    return summary


def run_stepped(recording: str | Path, outdir: str | Path, objective: str, step_um: float,
                direction: int | None = None, lateral_um_per_px_full: float | None = None,
                settings: zstack.ZSettings | None = None, log=print, objset: ObjectiveSet | None = None,
                field_curvature: str | Path | None = None, save_curvature: str | Path | None = None) -> dict:
    """Every frame of the recording, in order, as one stepped sweep (zstack.reconstruct_stepped)."""
    obj = resolve(objective, objset=objset)
    man = load_manifest(recording)
    store = CalibrationStore(None)
    if lateral_um_per_px_full:
        store.get(obj).lateral_um_per_px_full = lateral_um_per_px_full
    channel = native_focus_channel(man.meta.get("readback"))
    frames, corrupt = [], 0
    for f in man.files:
        img = decode(f)
        if img is None:
            corrupt += 1
            continue
        frames.append(focus_signal(img, channel) if img.ndim == 3 else img)
    if not frames:
        raise ValueError("no readable frames in the recording")
    h, w = frames[0].shape[:2]
    cal = store.get(obj)
    um = cal.um_per_px(w, obj, h)
    st = settings or zstack.ZSettings(workers=1)
    ref = (load_field_curvature(field_curvature, obj.name, (h, w), channel, direction is not None)
           if field_curvature else None)
    results = []
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    entry = {"index": 1, "frames": len(frames)}
    try:
        r = zstack.reconstruct_stepped(frames, step_um, obj, um, z_sign=direction, settings=st,
                                       step_source="--stepped", field_curvature=ref, focus_channel=channel)
    except (ValueError, MemoryError) as e:
        entry["error"] = str(e)
        log(f"stepped sweep: not reconstructed: {e}")
    else:
        r.update(z_status="ESTIMATED", z_source=f"stepped sweep, {step_um:g} µm per step (--stepped, as stated)",
                 lateral_status=cal.lateral_status_for(w, h).value)
        d = out / "sweep-01"
        export.write_report_bundle(d, r, {"microtopos": __version__})
        export.export_height(d / "height.tif", "tif", r["sl_surface"], r["um_per_px"], r["z_unit"])
        entry.update({k: r.get(k) for k in ("frames_used", "valid_fraction", "z_unit", "z_orientation", "Sq", "Sa",
                                            "Sz")})
        entry.update(folder=d.name, pauses=len(r["stepped_pauses"]))
        results.append(r)
        log(f"stepped sweep: {len(r['stepped_pauses'])} pauses, {r['valid_fraction']:.0%} valid, Sq {r.get('Sq')}")
    summary = {"microtopos": __version__, "recording": str(Path(recording).resolve()),
               "manifest_sha256": hashlib.sha256((Path(recording) / "frames.json").read_bytes()).hexdigest(),
               "frames": len(man.files), "corrupt_frames": corrupt, "manifest_warnings": man.warnings,
               "objective": objective, "objective_spec": obj.to_dict(), "stepped_um": step_um,
               "direction": direction, "lateral_um_per_px_full": lateral_um_per_px_full,
               "proc_width": st.proc_width, "measure": st.measure, "sweeps": [entry],
               "focus_channel": channel, "field_curvature": ref.to_json() if ref else None,
               "ok": 0 if "error" in entry else 1}
    (out / "batch.json").write_text(json.dumps(export._jsonable(summary), indent=1, allow_nan=False),
                                    encoding="utf-8")
    if save_curvature:
        log(f"field curvature: {save_field_curvature(save_curvature, results, obj.dof_um).describe()}")
    return summary


def main(argv=None):
    from . import safe_console

    safe_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", nargs="?")
    ap.add_argument("outdir", nargs="?")
    ap.add_argument("--objective", help="objective name from your objective list (default: 10x / 0.25 if listed, "
                                        "else the first objective)")
    ap.add_argument("--objectives", metavar="FILE", help="objective list to use instead of the one in the data folder")
    ap.add_argument("--list-objectives", action="store_true", help="print the objective list and exit")
    ap.add_argument("--z-um-per-frame", type=float, help="knob travel per source frame for these sweeps (µm)")
    ap.add_argument("--direction", choices=("up", "down"), help="focal plane moved up (toward the objective) or down")
    ap.add_argument("--um-per-px", type=float, help="calibrated lateral scale at 1920 px width (µm/px)")
    ap.add_argument("--stepped", type=float, metavar="STEP_UM",
                    help="the recording is one stepped sweep with this many µm per step (knob µm per division x "
                         "divisions per turn)")
    ap.add_argument("--field-curvature", metavar="REF.json",
                    help="subtract this field-curvature reference (a file written by --save-field-curvature, or the "
                         "program's calibration.json)")
    ap.add_argument("--save-field-curvature", metavar="REF.json",
                    help="the recording is one sweep of a flat, textured surface: write its field curvature here")
    logs.add_cli_options(ap)
    a = ap.parse_args(argv)
    logs.setup_from_args(a, "microtopos-batch")
    if a.objectives:
        src = Path(a.objectives)
        try:
            objset = ObjectiveSet.from_json(json.loads(src.read_text(encoding="utf-8")))
        except (OSError, ValueError) as e:  # ObjectiveError and JSONDecodeError are ValueErrors
            sys.exit(f"--objectives {src}: {e}")
    else:
        src = default_data_dir() / "objectives.json"
        objset = load_set(src.parent)
        if objset.load_error:
            sys.exit(objset.load_error)
    if a.list_objectives:
        print(f"Objective list: {src if src.exists() else 'built-in default'} ({objset.source})")
        for o in objset.objectives:
            print(f"  {o.name!r}: {o.magnification:g}x, NA {o.na:g}, n {o.immersion_n:g}"
                  + (f", cover {o.cover}" if o.cover else ""))
        sys.exit(0)
    if not (a.recording and a.outdir):
        ap.error("RECORDING and OUTDIR are required")
    name = a.objective or ("10x / 0.25" if "10x / 0.25" in objset else objset.names[0])
    if name not in objset:
        sys.exit(f"--objective {name!r} is not in the objective list; choose one of: "
                 + ", ".join(repr(n) for n in objset.names))
    if a.z_um_per_frame is not None and a.z_um_per_frame <= 0:
        sys.exit("--z-um-per-frame must be positive")
    if a.stepped is not None and not a.stepped > 0:
        sys.exit("--stepped must be positive")
    if a.stepped is not None and a.z_um_per_frame is not None:
        sys.exit("--stepped and --z-um-per-frame exclude each other")
    curvature = {"field_curvature": a.field_curvature, "save_curvature": a.save_field_curvature}
    if any(curvature.values()) and (not a.direction or (a.stepped is None and a.z_um_per_frame is None)):
        sys.exit("field curvature needs heights in µm with a known sign: give --direction, and --stepped or "
                 "--z-um-per-frame")
    try:
        if a.stepped is not None:
            s = run_stepped(a.recording, a.outdir, name, a.stepped, {"up": 1, "down": -1}.get(a.direction),
                            a.um_per_px, objset=objset, **curvature)
        else:
            s = run_batch(a.recording, a.outdir, name, a.z_um_per_frame,
                          {"up": 1, "down": -1}.get(a.direction), a.um_per_px, objset=objset, **curvature)
    except (ObjectiveError, FieldCurvatureError) as e:
        sys.exit(str(e))
    ok = sum("error" not in x for x in s["sweeps"])
    print(f"{len(s['sweeps'])} sweep(s) detected, {ok} reconstructed; summary in {Path(a.outdir) / 'batch.json'}")
    # Non-zero unless every detected sweep reconstructed: a batch in which all sweeps failed used to exit 0.
    sys.exit(0 if s["sweeps"] and ok == len(s["sweeps"]) else 2)


if __name__ == "__main__":
    main()
