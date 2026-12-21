# PyInstaller spec for the portable MicroTopos executables (used by packaging/build.py).
# -*- mode: python -*-
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

hidden = collect_submodules("pyqtgraph", filter=lambda m: not m.startswith(("pyqtgraph.examples", "pyqtgraph.jupyter")))
hidden += collect_submodules("OpenGL") + collect_submodules("skimage")
hidden += collect_submodules("serial")  # Grbl stage driver; the platform-specific list_ports_* modules load by name
datas = collect_data_files("pyqtgraph", excludes=["**/examples/**"]) + collect_data_files("skimage")
datas.append((str(Path(SPECPATH).parent / "microtopos" / "gui" / "icons"), "microtopos/gui/icons"))
# USB cameras MicroTopos drives itself (usbcam.py, imported on first use): python-libusb1, and the libusb build that
# libusb-package ships (its own PyInstaller hook bundles the library), so no system libusb is needed on any platform
hidden += ["usb1", "libusb_package"]

a = Analysis(
    ["entry.py"],
    hiddenimports=hidden,
    datas=datas,
    excludes=["matplotlib", "tkinter", "IPython", "pytest", "pyqtgraph.examples", "pyqtgraph.jupyter"],
)

if sys.platform.startswith("linux"):
    # Never bundle the host's graphics, X11, font, system-bus or compiler-runtime libraries: they must match
    # the user's own drivers and desktop (AppImage "excludelist" practice).
    SYSTEM = (
        "libGL.so", "libGLX.so", "libGLdispatch.so", "libOpenGL.so", "libEGL.so", "libGLESv2.so", "libgbm.so",
        "libdrm.so", "libX11.so", "libX11-xcb.so", "libxcb.so", "libxcb-glx.so", "libxcb-dri2.so", "libxcb-dri3.so",
        "libxcb-present.so", "libxcb-sync.so", "libxshmfence.so", "libXext.so", "libXau.so", "libXdmcp.so",
        "libfontconfig.so", "libfreetype.so", "libexpat.so", "libdbus-1.so", "libasound.so", "libwayland-",
        "libglib-2.0.so", "libgobject-2.0.so", "libgio-2.0.so", "libgmodule-2.0.so", "libgthread-2.0.so",
        "libpcre.so", "libpcre2-8.so", "libuuid.so", "libsystemd.so", "libudev.so",
        # compiler runtime and compression libraries that Mesa's drivers also link: an older bundled
        # libstdc++ from the build host made the system's LLVM-based GL driver fail to load (GLX abort).
        # The build host is the oldest supported Ubuntu, so the user's versions are always new enough.
        "libstdc++.so", "libgcc_s.so", "libz.so", "libzstd.so",
    )
    a.binaries = [b for b in a.binaries if not b[0].split("/")[-1].startswith(SYSTEM)]

pyz = PYZ(a.pure)
if sys.platform == "darwin":
    exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="microtopos", console=False)
    coll = COLLECT(exe, a.binaries, a.datas, name="microtopos")
    app = BUNDLE(coll, name="microtopos.app", bundle_identifier="org.microtopos.MicroTopos",
                 info_plist={"NSCameraUsageDescription": "MicroTopos reads the microscope camera to stitch mosaics "
                             "and measure height maps.", "NSHighResolutionCapable": True})
else:
    exe = EXE(pyz, a.scripts, a.binaries, a.datas, [], name="microtopos", console=True,
              hide_console="hide-early" if sys.platform == "win32" else None)
