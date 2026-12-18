# Complete Guide to the Virtual Camera Feature

## Quick Start

### 1. Start the Server

```bash
python app.py --transport virtualcam --model wav2lip --avatar_id wav2lip256_avatar1
```

**OBS Studio**: Add Video Capture Device -> OBS Virtual Camera

You need to download and launch OBS Studio first.

### 2. Open the Control Page

Open in your browser: **http://localhost:8010/virtualcam.html**

### 3. Control the Digital Human

- Enter text and click "Send Text" to make the digital human speak
- Click "Interrupt" to stop the current speech
- Or use keyboard shortcuts: `Ctrl+Enter` to send, `Escape` to interrupt

### 4. Use in Other Applications

- **Zoom/Teams**: Select the camera "OBS Virtual Camera"
- In Tencent Meeting (VooV Meeting), select the virtual camera as shown below:

![1782554830929](image/virtualcam_guide/1782554830929.png)

---

## Feature Overview

### Key Features

✅ Background rendering — no browser page required  
✅ Automatic audio device — automatically detects the system default speaker  
✅ Color fix — automatic BGR-to-RGB conversion  
✅ Web control panel — full HTTP API and web UI control  
✅ Real-time monitoring — live speaking status and device information  

### Run Modes

| Mode | Command | Description |
| ---- | ------- | ----------- |
| Virtual Camera | `--transport virtualcam` | Runs in the background and streams to OBS Virtual Camera |
| WebRTC | `--transport webrtc` | Standard mode accessed via browser |

---

## User Guide

### OBS Studio Installation and Setup

#### Relationship Between OBS and pyvirtualcam

- **OBS Studio**: Provides the virtual camera device driver
- **pyvirtualcam**: Python library that pushes video frames to the virtual camera
- **Zoom/Teams/Tencent Meeting**: Reads video from the virtual camera

**Workflow**: OBS creates the device -> pyvirtualcam pushes the stream -> Other apps read it

#### Installation Steps

1. **Download and install OBS Studio**

   - Official website: https://obsproject.com/
2. **Launch OBS Studio once before first use**

   - Open OBS Studio (first time)
   - This activates the virtual camera device
   - Close OBS (the device is now registered with the system)
3. **Verify that the virtual camera is registered**

   ```python
   import pyvirtualcam

   try:
       cam = pyvirtualcam.Camera(width=640, height=480, fps=30)
       print(f"Success: {cam.device}")  # Expected output: OBS Virtual Camera
       cam.close()
   except Exception as e:
       print(f"Failed: {e}")
   ```

**Important Notes**:

- ✅ OBS must be launched once on first use
- ✅ After that, OBS does not need to stay open; the device remains available
- ✅ The device persists across system restarts

### Prerequisites

```bash
# Install Python dependencies after installing OBS Studio
pip install pyvirtualcam pyaudio
```

### Basic Usage

#### Automatic Audio Device (Recommended)

```bash
python app.py --transport virtualcam --model wav2lip --avatar_id wav2lip256_avatar1
```

#### Manually Specify an Audio Device

```bash
# 1. List available audio devices
python list_audio_devices.py

# 2. Specify the device index
python app.py --transport virtualcam --audio_output_device 25
```

#### Using YAML Configuration

```yaml
# config.yaml
transport: virtualcam
model: wav2lip
avatar_id: wav2lip256_avatar1
audio_output_device: 25  # Optional
```

```bash
python app.py  # Automatically loads config.yaml
```

---

## Control Page Features

URL: **http://localhost:8010/virtualcam.html**

### Modules

| Module | Functionality |
| ------ | ------------- |
| **Status Display** | Live speaking status, virtual camera info, audio device info |
| **Speech Output** | Text input, send text, interrupt playback, quick phrases |
| **Runtime Config** | Read-only display of current runtime settings (Avatar, TTS, voice, etc.) |
| **History** | Saves the last 20 sent messages; click to replay |

### Keyboard Shortcuts

| Shortcut | Action |
| -------- | ------ |
| `Ctrl + Enter` | Send text |
| `Escape` | Interrupt playback |

### HTTP API

```bash
# Send text
curl -X POST http://localhost:8010/human \
  -H "Content-Type: application/json" \
  -d '{"sessionid":"0","type":"echo","text":"Hello"}'

# Interrupt speech
curl -X POST http://localhost:8010/interrupt_talk \
  -H "Content-Type: application/json" \
  -d '{"sessionid":"0"}'

# Query speaking status
curl -X POST http://localhost:8010/is_speaking \
  -H "Content-Type: application/json" \
  -d '{"sessionid":"0"}'

# Get full status and configuration
curl http://localhost:8010/api/virtualcam/status
```

---

## Audio Device Configuration

### List Devices

```bash
python list_audio_devices.py
```

Example output:

```
[Output Devices]:

Device Index: 5
  Name: Speakers (2- Realtek(R) Audio)
  Output Channels: 2

Device Index: 25
  Name: Speakers (2- Realtek(R) Audio)
  Host API: Windows WASAPI
```

### Device Selection Recommendations

1. **Prefer WASAPI devices** (typically index 22–27) — low latency
2. **DirectSound devices** (typically index 15–21) — broad compatibility
3. **Leave empty for system default** — automatic selection, easiest setup

---

## FAQ / Troubleshooting

### Q1: No Sound

**Troubleshooting steps**:

1. Check the startup log:

   ```
   [VirtualCam Audio] Using default output device: Speakers (index 25)
   ```
2. Verify that the device index is an output device:

   ```bash
   python list_audio_devices.py
   ```
3. Manually specify the audio device:

   ```bash
   python app.py --transport virtualcam --audio_output_device 25
   ```
4. Confirm TTS is working properly (look for `doubao tts Time to first chunk` or similar in the logs)

### Q2: Video Colors Look Blue-Tinted

**Already fixed**: The code automatically converts BGR -> RGB.

### Q3: RuntimeError: virtual camera output could not be started

**Cause**: The virtual camera device is not registered or not activated.

**Solution**:

1. Make sure OBS Studio is installed: https://obsproject.com/
2. **Launch OBS Studio once before first use**:
   - Open OBS Studio
   - Close OBS (the device is now activated)
3. Verify the device is registered:
   ```python
   import pyvirtualcam
   cam = pyvirtualcam.Camera(width=640, height=480, fps=30)
   print(cam.device)  # Expected output: OBS Virtual Camera
   ```
4. After that, OBS does not need to be open; the device is available automatically.

### Q4: ModuleNotFoundError: No module named 'pyaudio'

```bash
pip install pyaudio
# or
pip install pipwin && pipwin install pyaudio
```

### Q5: ModuleNotFoundError: No module named 'pyvirtualcam'

```bash
pip install pyvirtualcam
```

### Q6: How to Verify the Virtual Camera Is Working?

1. Check the startup log:

   ```
   VirtualCam output started: OBS Virtual Camera with resolution 1280x720
   ```
2. Verify in OBS:

   - Add a "Video Capture Device"
   - Select "OBS Virtual Camera"
   - You should see the digital human video feed
3. Send a test message:

   ```bash
   curl -X POST http://localhost:8010/human -H "Content-Type: application/json" -d '{"sessionid":"0","type":"echo","text":"Test"}'
   ```

### Q7: High Audio Latency

**Optimizations**:

1. Use a WASAPI device (low latency)
2. Close other audio applications
3. Check CPU usage

---

## Technical Architecture

### Rendering Pipeline

```
app.py
  └─> Create Session 0
      └─> render() thread
          └─> inference() generates frames
              └─> process_frames() pushes frames
                  └─> virtualcam.py
                      ├─> Video: BGR->RGB -> pyvirtualcam
                      └─> Audio: PyAudio -> Speakers
```

### API Endpoints

| Endpoint | Method | Function |
| -------- | ------ | -------- |
| `/human` | POST | Send text |
| `/interrupt_talk` | POST | Interrupt speech |
| `/is_speaking` | POST | Query speaking status |

### Key Files

| File | Purpose |
| ---- | ------- |
| `config.py` | CLI argument definitions |
| `app.py` | Startup logic |
| `base_avatar.py` | Rendering thread |
| `streamout/virtualcam.py` | Virtual camera output |
| `web/virtualcam.html` | Web control page |
| `list_audio_devices.py` | Audio device listing utility |

---

## Summary

The virtual camera feature is fully implemented and supports:

✅ **Core Features** — automatic audio detection, color fix, background rendering  
✅ **Ease of Use** — web control panel, HTTP API, interactive controls  
✅ **Stability** — dedicated threads, exception handling, resource management  

You can now easily stream your digital human to Zoom, Teams, OBS, and other applications!
