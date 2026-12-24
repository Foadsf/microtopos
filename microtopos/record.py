"""Record the camera stream for offline replay: the camera's exact MJPEG bytes when the backend delivers them,
otherwise lossless PNG of the decoded frames (the manifest says which).

    uv run microtopos-record OUTDIR [--seconds 180] [--exposure 300]

Writes OUTDIR/000000.jpg (or .png) ... and OUTDIR/frames.json (manifest: per-frame file, sequence, time, size,
checksum, and the effective camera settings). OUTDIR must be new or empty. Replay with
`uv run microtopos --replay OUTDIR`. Exits non-zero when no frame was saved or a write failed.
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2

from .camera import CameraSource, UsbCameraSource, list_cameras, make_camera_source
from .recording import RecordingError, RecordingWriter


def main(argv=None):
    from . import safe_console

    safe_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir")
    ap.add_argument("--seconds", type=float, default=180)
    ap.add_argument("--exposure", type=int, default=300, help="device units (UVC: 100 us); 0 = automatic")
    ap.add_argument("--camera", default="okular", help="substring of the camera name")
    ap.add_argument("--gain", type=float, default=1.0, help="analog gain, for cameras that have one (USB ToupTek)")
    a = ap.parse_args(argv)
    cams = [c for c in list_cameras() if a.camera.lower() in c.name.lower()] or list_cameras()
    if not cams:
        sys.exit("no camera found")
    if cams[0].usb is not None:
        return _record_usb(a, cams[0])
    src = CameraSource(cams[0])
    controls = src.set_manual_exposure(None if a.exposure == 0 else a.exposure)
    cap = src.open()
    raw_ok = cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)  # ask for the MJPEG bytes undecoded
    try:
        writer = RecordingWriter(a.outdir, cams[0].name, {**src.readback, "raw_mode_accepted": bool(raw_ok)},
                                 controls)
    except FileExistsError as e:
        sys.exit(str(e))
    t0 = time.perf_counter()
    last_print, seq, failed = -10.0, 0, None
    try:
        while (t := time.perf_counter() - t0) < a.seconds:
            ok, buf = cap.read()
            if not ok or buf is None:
                continue
            seq += 1
            writer.add(buf, seq, t)
            if t - last_print >= 10:
                print(f"{t:5.0f} s  {writer.n} frames ({writer.meta['mode']})", flush=True)
                last_print = t
    except RecordingError as e:
        failed = str(e)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        n = writer.close()
    mb = writer.bytes / 1e6
    print(f"saved {n} frames ({mb:.1f} MB, {writer.meta['mode']}) to {writer.folder}")
    if writer.meta["mode"] == "decoded-png":
        print("note: the backend did not deliver MJPEG bytes; frames were saved as lossless PNG of the decoded image")
    if failed:
        sys.exit(f"recording failed: {failed}")
    if n == 0:
        sys.exit("no frames were saved")


def _record_usb(a, info) -> None:
    """A camera MicroTopos drives over libusb: its capture thread records the demosaiced frames (lossless PNG)."""
    w, h = (int(v) for v in info.usb.model.modes[0].label.split("x"))
    src: UsbCameraSource = make_camera_source(info, w, h, gain=a.gain)
    src.set_manual_exposure(None if a.exposure == 0 else a.exposure)
    src.start()
    try:
        t0 = time.perf_counter()
        while src.latest() is None:
            if src.error and not src._thread.is_alive() or time.perf_counter() - t0 > 15:
                sys.exit(f"camera did not start: {src.error or 'no frames within 15 s'}")
            time.sleep(0.05)
        try:
            src.start_recording(a.outdir)
        except FileExistsError as e:
            sys.exit(str(e))
        t0 = time.perf_counter()
        last_print = -10.0
        try:
            while (t := time.perf_counter() - t0) < a.seconds and src.recording:
                if t - last_print >= 10:
                    print(f"{t:5.0f} s  {src.rec_frames} frames", flush=True)
                    last_print = t
                time.sleep(0.1)
        except KeyboardInterrupt:
            pass
        folder = src.rec_dir
        n = src.stop_recording()
    finally:
        src.stop()
    print(f"saved {n} frames (decoded-png) to {folder}; camera settings: {src.applied}")
    if src.rec_error:
        sys.exit(f"recording failed: {src.rec_error}")
    if n == 0:
        sys.exit("no frames were saved")


if __name__ == "__main__":
    main()
