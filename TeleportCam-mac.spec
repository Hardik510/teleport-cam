# PyInstaller recipe for the macOS app (TeleportCam.app).
from PyInstaller.utils.hooks import collect_all

datas, binaries, hiddenimports = [], [], ["pyvirtualcam"]
for pkg in ("mediapipe", "pyvirtualcam"):
    d, b, h = collect_all(pkg)
    datas += d; binaries += b; hiddenimports += h

a = Analysis(["teleport.py"], binaries=binaries, datas=datas, hiddenimports=hiddenimports)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="TeleportCam", console=False, argv_emulation=False)
coll = COLLECT(exe, a.binaries, a.datas, name="TeleportCam")
app = BUNDLE(
    coll,
    name="TeleportCam.app",
    icon="icon.png",
    bundle_identifier="com.hardik510.teleportcam",
    info_plist={
        "CFBundleDisplayName": "Teleport Cam",
        "NSCameraUsageDescription": "Teleport Cam uses your webcam to show you in video calls and to detect the teleport gesture.",
        "NSHighResolutionCapable": True,
        "LSMinimumSystemVersion": "13.0",
    },
)
