# Teleport Cam

Vanish from Google Meet (or Zoom/Teams) with a two-finger salute to the forehead, like Instant Transmission. Do it again to come back.

## One-time setup (Windows)
1. Install **OBS Studio** (free, obsproject.com). It provides the "OBS Virtual Camera" driver. OBS doesn't need to be open.
2. Download **TeleportCam.exe** from the [latest release](../../releases/latest) and run it. If Windows SmartScreen warns, click **More info → Run anyway**.

## One-time setup (Mac: Intel with macOS 13 Ventura or newer, or Apple Silicon)
1. Install **OBS Studio** (obsproject.com). Open it once, click **Start Virtual Camera**, and approve the camera extension if macOS asks (System Settings → General → Login Items & Extensions → Camera Extensions). Then click **Stop Virtual Camera** and quit OBS.
2. Download **TeleportCam-Mac-Intel.zip** (Intel Macs) or **TeleportCam-Mac-AppleSilicon.zip** (M1–M4) from the [latest release](../../releases/latest), unzip it, and move **TeleportCam.app** to Applications.
3. The first time, **right-click TeleportCam.app → Open → Open** (it isn't from the App Store, so macOS asks once). Allow camera access when asked.

## Each meeting
1. Start **TeleportCam.exe** *before* joining. When asked, step out of the picture for 3 seconds so it can capture the empty room.
2. In Google Meet: **⋮ → Settings → Video → Camera → OBS Virtual Camera**.
3. Two fingers on your forehead, hold for half a second → you teleport out. Same gesture to come back.

Preview window keys: **T** teleport manually · **SPACE** re-capture the empty room · **C** next webcam · **Q** quit.

Tips: keep the webcam still, and good, steady lighting gives the cleanest empty room.
