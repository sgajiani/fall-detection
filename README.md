# Fall Detection System with Vision Analysis

A comprehensive fall detection system that combines pose estimation, YOLO object detection, and AI-powered vision analysis to detect and analyze falls from webcam feeds and video files.

## 🌟 Features

### Core Functionality
- **Three Detection Modes**: Single detection, continuous monitoring, and video file analysis
- **Real-time Fall Detection**: Uses YOLO v8 for person detection and MediaPipe for pose estimation
- **AI Vision Analysis**: Gemini-powered detailed fall analysis and assessment
- **HTTP Notifications**: Configurable push notifications to multiple endpoints
- **Frame Capture**: Automatic saving of fall frames for analysis
- **Cooldown Protection**: Prevents spam detection with configurable cooldown periods

### Detection Modes
- **📷 Single Detection**: Monitors webcam until first fall is detected, then returns
- **🔄 Continuous Detection**: Monitors webcam indefinitely with fall cooldown protection
- **🎬 Video Analysis**: Analyzes uploaded video files for fall detection

### Advanced Capabilities
- **Asynchronous Processing**: Non-blocking vision analysis using threading
- **Flexible Configuration**: Camera settings, detection thresholds, and runtime limits
- **Comprehensive Logging**: Detailed logs and JSON analysis reports
- **Health Monitoring**: Built-in health checks and status endpoints
- **CORS Support**: Cross-origin resource sharing for web integration

## 🏗️ Architecture

```
                    ┌─────────────────────────────────────────────────────────┐
                    │                Fall Detection System                    │
                    └─────────────────────────────────────────────────────────┘
                                            │
                        ┌───────────────────┼───────────────────┐
                        │                   │                   │
                   📷 Single          🔄 Continuous        🎬 Video
                   Detection           Detection           Analysis
                        │                   │                   │
                        └───────────────────┼───────────────────┘
                                            │
                    ┌─────────────────────────────────────────────────────────┐
                    │              Core Detection Engine                      │
                    │         (YOLO v8 + MediaPipe Pose)                      │
                    └─────────────────────────────────────────────────────────┘
                                            │
                    ┌─────────────────────────────────────────────────────────┐
                    │             Vision Analysis (Gemini AI)                 │
                    └─────────────────────────────────────────────────────────┘
                                            │
                            ┌───────────────┼───────────────┐
                            │               │               │
                    ┌───────────────┐ ┌──────────────┐ ┌─────────────┐
                    │ HTTP Push     │ │ JSON Logs    │ │ Fall Frames │
                    │ Notifications │ │ & Reports    │ │ (Images)    │
                    └───────────────┘ └──────────────┘ └─────────────┘
```

## 📋 Prerequisites

### Python Dependencies
```bash
pip install fastapi uvicorn opencv-python mediapipe ultralytics httpx python-dotenv pydantic
```

### Required Models
- **YOLO v8**: `yolov8l.pt` (automatically downloaded)
- **MediaPipe**: Pose estimation model (included with mediapipe)

### API Keys
- **Gemini API Key**: Required for vision analysis
  - Set as environment variable: `GEMINI_API_KEY=your_key_here`
  - Or pass directly in API calls

## 🚀 Quick Start

### 1. Environment Setup
```bash
# Create .env file
echo "GEMINI_API_KEY=your_gemini_api_key_here" > .env

# Install dependencies
pip install -r requirements.txt
```

### 2. Start the Services
```bash
# Terminal 1 - Start the main detection service
python notification_sender.py

# Terminal 2 - Start the notification listener (optional for testing)
python notification_listener.py
```

The main service will start on `http://localhost:8000` with the following endpoints:
- **Health Check**: `GET /health`
- **📷 Single Detection**: `POST /detect-fall-single`
- **🔄 Continuous Detection**: `POST /detect-fall-continuous`
- **🎬 Video Analysis**: `POST /detect-fall-video`
- **Frame Analysis**: `POST /analyze-frame`
- **Test Notifications**: `POST /test-notification`

### 3. Test the System
```bash
# Test single detection (webcam)
python single_client.py

# Test continuous detection (webcam)
python continuous_client.py

# Test video analysis
python video_client.py
```

## 📡 API Endpoints

### 📷 Single Detection (Webcam)
**POST** `/detect-fall-single`

Monitors webcam until the first fall is detected, then returns immediately.

**Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `camera_index` | int | 0 | Camera device index |
| `notification_endpoints` | str | required | JSON array of notification URLs |
| `notification_headers` | str | optional | JSON object of HTTP headers |
| `device_id` | str | "webcam" | Device identifier |
| `location` | str | "Webcam Feed" | Location description |
| `display_feed_flag` | bool | true | Show live camera feed |
| `save_fall_frame_flag` | bool | true | Save frames when falls detected |
| `max_wait_time` | int | 600 | Maximum wait time in seconds |
| `api_key` | str | optional | Gemini API key |

**Response (Fall Detected):**
```json
{
  "status": "fall_detected",
  "message": "Fall detected with 0.85 confidence",
  "camera_index": 0,
  "device_id": "webcam_test",
  "location": "Living Room",
  "fall_detected": true,
  "posture": "Falling",
  "confidence": 0.85,
  "torso_angle": 67.3,
  "detection_timestamp": "2025-01-22 14:30:45",
  "fall_frame_path": "output/20250122143045_fall.jpg",
  "mode": "single_detection",
  "vision_analysis_started": true
}
```

### 🔄 Continuous Detection (Webcam)
**POST** `/detect-fall-continuous`

Monitors webcam continuously until manually stopped. Detects multiple falls with cooldown protection.

**Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `camera_index` | int | 0 | Camera device index |
| `notification_endpoints` | str | required | JSON array of notification URLs |
| `notification_headers` | str | optional | JSON object of HTTP headers |
| `device_id` | str | "webcam_camera" | Device identifier |
| `location` | str | "Webcam Feed" | Location description |
| `display_feed_flag` | bool | true | Show live camera feed |
| `save_fall_frame_flag` | bool | true | Save frames when falls detected |
| `fall_cooldown` | float | 5.0 | Seconds between detections |
| `max_runtime` | int | optional | Maximum runtime in seconds |
| `api_key` | str | optional | Gemini API key |

**Response (Session Completed):**
```json
{
  "status": "session_completed",
  "message": "Continuous monitoring session completed - 2 falls detected",
  "camera_index": 0,
  "device_id": "webcam_camera",
  "location": "Living Room",
  "session_completed": true,
  "total_falls_detected": 2,
  "session_duration": 345.7,
  "mode": "continuous_detection",
  "notifications_sent": true
}
```

### 🎬 Video Analysis
**POST** `/detect-fall-video`

Analyzes uploaded video files for fall detection.

**Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `file` | file | required | Video file (mp4, avi, mov, mkv, wmv, flv, webm) |
| `notification_endpoints` | str | required | JSON array of notification URLs |
| `notification_headers` | str | optional | JSON object of HTTP headers |
| `device_id` | str | "video_device" | Device identifier |
| `location` | str | "Video Analysis" | Location description |
| `display_feed_flag` | bool | true | Show video playback with annotations |
| `save_fall_frame_flag` | bool | true | Save frames when falls detected |
| `api_key` | str | optional | Gemini API key |

**Response (Fall Detected):**
```json
{
  "status": "fall_detected",
  "message": "Fall detected in video 'test_video.mp4' at frame 156 (5.2s)",
  "filename": "test_video.mp4",
  "device_id": "video_device",
  "location": "Video Analysis",
  "fall_detected": true,
  "posture": "Falling",
  "confidence": 0.87,
  "torso_angle": 71.5,
  "detection_timestamp": "2025-01-22 14:30:45",
  "fall_frame_path": "output/20250122143045_video_fall.jpg",
  "video_frame_position": 156,
  "video_time_position": 5.2,
  "mode": "video_detection",
  "vision_analysis_started": true
}
```

### Frame Analysis
**POST** `/analyze-frame`

Upload a single image for AI-powered fall analysis.

**Parameters:**
- `file`: Image file (jpg, png, etc.)
- `api_key`: Gemini API key (optional)

### Test Notifications
**POST** `/test-notification`

Test notification endpoint connectivity.

**Body:**
```json
{
  "endpoint": "http://localhost:8001/notify",
  "headers": {"Content-Type": "application/json"},
  "timeout": 30
}
```

### Health Check
**GET** `/health`

Returns service status and available endpoints.

## 🔧 Configuration

### Detection Parameters
```python
# Pose thresholds (in degrees)
STANDING_THRESHOLD = 25.0  # Below this = standing
LYING_THRESHOLD = 65.0     # Above this = lying/falling

# Performance settings
FRAME_SKIP_INTERVAL = 5    # Process every 5th frame
```

### Notification Configuration
```python
# Example notification setup
notification_config = {
    "endpoint": "http://your-server.com/webhook",
    "headers": {
        "Content-Type": "application/json",
        "Authorization": "Bearer your_token"
    },
    "timeout": 30,
    "retry_attempts": 3,
    "retry_delay": 5
}
```

## 📁 File Structure

```
fd-stream/
├── notification_sender.py      # Main FastAPI service with all endpoints
├── fall_detection.py           # Core fall detection logic (3 modes)
├── vision_analysis.py          # AI vision analysis
├── notification_listener.py    # Test notification listener
├── single_client.py           # 📷 Single detection test client
├── continuous_client.py       # 🔄 Continuous detection test client  
├── video_client.py            # 🎬 Video analysis test client
├── output/                    # Generated files
│   ├── *_fall.jpg            # Webcam fall frame captures
│   ├── *_video_fall.jpg      # Video fall frame captures
│   ├── *_fall_alert.json     # Single detection alerts
│   └── *_comprehensive_log.json # Continuous detection logs
├── .env                       # Environment variables
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## 🎯 Detection Modes Comparison

| Feature | 📷 Single | 🔄 Continuous | 🎬 Video |
|---------|-----------|---------------|----------|
| **Input Source** | Webcam | Webcam | Video File |
| **Detection Behavior** | Stop after first fall | Monitor indefinitely | Analyze entire video |
| **Cooldown Protection** | ❌ | ✅ | ❌ |
| **Real-time Display** | ✅ | ✅ | ✅ |
| **Multiple Falls** | ❌ | ✅ | ❌ (first only) |
| **Use Case** | Quick test/demo | Long-term monitoring | Post-incident analysis |
| **Client Script** | `single_client.py` | `continuous_client.py` | `video_client.py` |

## 🔍 Detection Process

### 1. Person Detection
- YOLO v8 detects persons in frame
- Confidence threshold: 0.5
- Processes every 5th frame for performance

### 2. Pose Analysis
- MediaPipe extracts pose landmarks
- Calculates torso angle from shoulder-hip line
- Determines posture: Standing, Sitting, or Falling

### 3. Fall Detection Logic
```python
if torso_angle > LYING_THRESHOLD:
    posture = "Falling"
    fall_detected = True
elif torso_angle < STANDING_THRESHOLD:
    posture = "Standing"
else:
    posture = "Sitting"
```

### 4. Vision Analysis (Async)
- Captures fall frame
- Sends to Gemini AI for detailed analysis
- Generates comprehensive assessment report
- Runs in separate thread (non-blocking)

## 📊 Vision Analysis Output

The AI vision analysis provides detailed insights:

```json
{
  "fall_id": "20250122_143045_fall.jpg",
  "fall_data": {
    "fall_detected": true,
    "confidence": 0.85,
    "torso_angle": 67.3,
    "detection_timestamp": "2025-01-22 14:30:45",
    "device_id": "webcam_test",
    "location": "Living Room"
  },
  "vision_analysis": {
    "analysis": "Detailed AI analysis of the fall including person position, environmental context, potential causes, severity assessment, and safety recommendations..."
  }
}
```

## 🚨 Notification System

### Notification Payload
```json
{
  "event_type": "fall_detected",
  "timestamp": "20250122_143045",
  "message": "Fall detected with 0.85 confidence",
  "data": {
    "fall_detected": true,
    "confidence": 0.85,
    "torso_angle": 67.3,
    "frame_number": 156,
    "detection_timestamp": "2025-01-22 14:30:45",
    "device_id": "webcam_test",
    "location": "Living Room",
    "fall_frame_path": "output/20250122_143045_fall.jpg"
  },
  "location": "Living Room",
  "device_id": "webcam_test"
}
```

### Multiple Endpoints
The system can send notifications to multiple endpoints simultaneously:
```python
endpoints = [
    "http://emergency-system.com/alert",
    "http://family-app.com/notification",
    "http://medical-center.com/webhook"
]
```

## 🛠️ Development

### Testing the System
```bash
# Test all detection modes
python single_client.py        # 📷 Single detection
python continuous_client.py    # 🔄 Continuous detection  
python video_client.py         # 🎬 Video analysis

# Test individual components
curl -X GET http://localhost:8000/health

# Test notifications
curl -X POST http://localhost:8000/test-notification \
  -H "Content-Type: application/json" \
  -d '{"endpoint": "http://localhost:8001/notify"}'
```

### Example API Usage

**Single Detection:**
```python
import requests
import json

response = requests.post("http://localhost:8000/detect-fall-single", data={
    "camera_index": 0,
    "notification_endpoints": json.dumps(["http://localhost:8001/notify"]),
    "device_id": "test_camera",
    "location": "Living Room",
    "max_wait_time": 60
})
```

**Continuous Detection:**
```python
response = requests.post("http://localhost:8000/detect-fall-continuous", data={
    "camera_index": 0,
    "notification_endpoints": json.dumps(["http://localhost:8001/notify"]),
    "device_id": "monitor_camera",
    "location": "Elderly Care Room",
    "fall_cooldown": 10.0
})
```

**Video Analysis:**
```python
with open('test_video.mp4', 'rb') as video_file:
    files = {'file': ('test_video.mp4', video_file, 'video/mp4')}
    data = {
        "notification_endpoints": json.dumps(["http://localhost:8001/notify"]),
        "device_id": "video_analyzer",
        "location": "Video Analysis Lab"
    }
    response = requests.post("http://localhost:8000/detect-fall-video", 
                           files=files, data=data)
```

### Custom Notification Listener
Create a simple listener for testing:
```python
from fastapi import FastAPI, Request
app = FastAPI()

@app.post("/notify")
async def receive_notification(request: Request):
    data = await request.json()
    print(f"🚨 Fall Alert Received:")
    print(f"   Device: {data.get('device_id')}")
    print(f"   Location: {data.get('location')}")
    print(f"   Confidence: {data.get('confidence')}")
    print(f"   Time: {data.get('detection_timestamp')}")
    return {"status": "received"}

# Run: uvicorn listener:app --port 8001
```

## 🚀 Quick Demo

### 1. Start All Services
```bash
# Terminal 1
python notification_sender.py

# Terminal 2  
python notification_listener.py
```

### 2. Test Single Detection
```bash
# Terminal 3
python single_client.py
# Follow prompts, simulate fall in front of camera
```

### 3. Test Video Analysis
```bash
# Terminal 3
python video_client.py
# Upload a video file containing a fall
```
