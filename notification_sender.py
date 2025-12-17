#!/usr/bin/env python3
"""
FastAPI-based Notification Sender Service
Sends HTTP push notifications when falls are detected
"""

from datetime import datetime
from fastapi import FastAPI, File, UploadFile, HTTPException, Form, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, HttpUrl
from typing import Optional, Dict, List
import httpx
import uvicorn
import os
import tempfile
import shutil
from pathlib import Path
import logging
import time
import json
from contextlib import asynccontextmanager
from dotenv import load_dotenv
import asyncio


# Load environment variables
load_dotenv()

from ultralytics import YOLO
from fall_detection import FallDetection
from vision_analysis import VisionAnalyzer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress ultralytics verbose logging
import ultralytics
logging.getLogger("ultralytics").setLevel(logging.WARNING)

# Global model instance
YOLO_MODEL = None

# Notification configuration
class NotificationConfig(BaseModel):
    endpoint: HttpUrl
    headers: Optional[Dict[str, str]] = {"Content-Type": "application/json"}
    timeout: Optional[int] = 30
    retry_attempts: Optional[int] = 3
    retry_delay: Optional[int] = 5

# Fall alert model 
class FallAlert(BaseModel):
    # Event metadata
    event_type: str = "fall_detected"
    message: str
    
    # Device and location info
    device_id: str
    location: str
    camera_index: int
    source: str
    
    # Fall detection data
    fall_detected: bool
    fall_id: str
    fall_number: int
    detection_timestamp: str
    confidence: float
    torso_angle: float
    posture: str
    frame_number: int
    fall_frame_path: Optional[str] = None
    
    # Vision analysis data
    vision_analysis_completed: bool = False
    vision_analysis_success: bool = False
    vision_analysis_text: Optional[str] = None
    vision_analysis_error: Optional[str] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan - startup and shutdown events"""
    # Startup
    global YOLO_MODEL
    try:
        logger.info("Loading YOLO model...")
        YOLO_MODEL = YOLO('yolov8l.pt', verbose=False)
        logger.info("YOLO model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load YOLO model: {str(e)}")
        raise e
    
    yield
    
    # Shutdown
    logger.info("Shutting down notification sender service...")


# Initialize FastAPI app
app = FastAPI(
    title="Fall Detection Notification Sender",
    description="FastAPI service for sending fall detection notifications",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def send_notification(config: NotificationConfig, payload: Dict) -> Dict:
    """
    Send HTTP POST notification
    """
    async with httpx.AsyncClient(timeout=config.timeout) as client:
        try:
            response = await client.post(
                str(config.endpoint),
                json=payload,
                headers=config.headers
            )
            return {
                "status": "sent",
                "listener_response": response.json()
            }
        except Exception as e:
            return {
                "status": "error",
                "details": str(e)
            }


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "service": "Fall Detection Notification Sender",
        "status": "running",
        "model_loaded": YOLO_MODEL is not None
    }


@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "service": "notification_sender",
        "model_loaded": YOLO_MODEL is not None,
        "endpoints": {
            "detect_fall_single": "/detect-fall-single",
            "detect_fall_continuous": "/detect-fall-continuous",
            "detect_fall_video": "/detect-fall-video",
            "test_notification": "/test-notification",
            "analyze_frame": "/analyze-frame"
        }
    }


@app.post("/test-notification")
async def test_notification(config: NotificationConfig):
    """
    Test notification endpoint connectivity
    """
    test_payload = {
        "event_type": "test_notification",
        "message": "This is a test notification from Fall Detection Sender",
        "device_id": "test_device",
        "location": "Test Location",
        "camera_index": 0,
        "source": "test",
        "fall_detected": False,
        "fall_id": "test",
        "fall_number": 0,
        "detection_timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        "confidence": 0.0,
        "torso_angle": 0.0,
        "posture": "test",
        "frame_number": 0,
        "fall_frame_path": None,
        "vision_analysis_completed": False,
        "vision_analysis_success": False,
        "vision_analysis_text": None,
        "vision_analysis_error": None
    }

    result = await send_notification(config, test_payload)

    if result["status"] == "sent":
        return {
            "status": "success",
            "message": "Test notification sent successfully",
            "result": result
        }
    else:
        raise HTTPException(status_code=400, detail=f"Test notification failed: {result.get('error')}")


@app.post("/analyze-frame")
async def analyze_frame(
    file: UploadFile = File(...),
    api_key: Optional[str] = Form(None)
):
    """
    Analyze a single frame image for fall assessment
    """
    try:
        # Validate API key
        api_key_to_use = api_key or os.getenv('GEMINI_API_KEY')
        if not api_key_to_use:
            raise HTTPException(status_code=400, detail="No API key available.")
        
        # Validate file format
        if not file.filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp')):
            raise HTTPException(
                status_code=400,
                detail="Unsupported image format. Supported: jpg, jpeg, png, bmp, tiff, webp"
            )
        
        # Save uploaded file temporarily
        temp_dir = tempfile.mkdtemp()
        temp_file_path = os.path.join(temp_dir, file.filename)
        
        try:
            with open(temp_file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            
            logger.info(f"Analyzing frame: {file.filename}")
            
            # Perform vision analysis
            analyzer = VisionAnalyzer()
            analysis_start_time = time.time()
            analysis_result = await asyncio.to_thread(analyzer.analyze_fall_frame, temp_file_path, api_key_to_use)
            analysis_duration = time.time() - analysis_start_time
            
            logger.info(f"Vision analysis completed in {analysis_duration:.2f} seconds")
            
            # Prepare response
            response = {
                "status": "success",
                "filename": file.filename,
                "analysis_duration": round(analysis_duration, 2),
                "vision_analysis": analysis_result
            }
            
            if analysis_result.get('analysis'):
                logger.info(f"✅ Vision analysis successful for {file.filename}")
                response["message"] = "Frame analysis completed successfully"
            else:
                logger.error(f"❌ Vision analysis failed for {file.filename}: {analysis_result.get('error', 'Unknown error')}")
                response["message"] = "Frame analysis failed"
                response["error"] = analysis_result.get('error', 'Unknown error')
            
            return response
            
        finally:
            # Clean up temp file
            try:
                shutil.rmtree(temp_dir)
            except Exception as e:
                logger.warning(f"Failed to clean up temp directory: {str(e)}")
                
    except Exception as e:
        logger.error(f"Error in frame analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Frame analysis failed: {str(e)}")



@app.post("/detect-fall-single")
async def detect_fall_single(
    camera_index: int = Form(0),
    notification_endpoints: str = Form(...),  
    notification_headers: Optional[str] = Form(None),
    device_id: Optional[str] = Form("webcam"),
    location: Optional[str] = Form("Webcam Feed"),
    display_feed_flag: bool = Form(True),
    save_fall_frame_flag: bool = Form(True),
    max_wait_time: int = Form(600),  
    api_key: Optional[str] = Form(None)
):
    """
    Single fall detection - returns immediately after detecting the first fall or timeout.
    Optimized for scenarios where you need to detect one fall event and get immediate results.
    """
    if YOLO_MODEL is None:
        raise HTTPException(status_code=500, detail="YOLO model not loaded")
    
    # Validate API key for vision analysis
    api_key_to_use = api_key or os.getenv('GEMINI_API_KEY')
    if not api_key_to_use:
        raise HTTPException(status_code=400, detail="API key required for vision analysis.")
    
    # Parse notification endpoints
    try:
        endpoints = json.loads(notification_endpoints)
        if not isinstance(endpoints, list):
            endpoints = [endpoints]
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON format for notification_endpoints")
    
    # Parse headers
    headers = {"Content-Type": "application/json"}
    if notification_headers:
        try:
            headers.update(json.loads(notification_headers))
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="Invalid JSON format for notification_headers")
    
    # Create notification configs
    notification_configs = []
    for endpoint in endpoints:
        notification_configs.append(NotificationConfig(
            endpoint=endpoint,
            headers=headers
        ))
    
    try:
        logger.info(f"Starting single fall detection on camera {camera_index} (max wait: {max_wait_time}s)")
        
        # Create vision analysis callback for single detection
        def single_vision_callback(fall_frame_path: str, fall_data: Dict):
            import threading
            
            def run_single_analysis():
                try:
                    analyzer = VisionAnalyzer()
                    logger.info(f"🔍 Starting vision analysis for single detection: {fall_frame_path}")
                    
                    analysis_result = analyzer.analyze_fall_frame(fall_frame_path, api_key_to_use)

                    # Create comprehensive fall alert
                    fall_alert = FallAlert(
                        message=f"Fall detected with {fall_data.get('confidence', 0):.2f} confidence",
                        device_id=device_id,
                        location=location,
                        camera_index=camera_index,
                        source=fall_data.get('source', 'webcam'),
                        fall_detected=fall_data.get('fall_detected', True),
                        fall_id=fall_data.get('fall_id', ''),
                        fall_number=fall_data.get('fall_number', 1),
                        detection_timestamp=fall_data.get('detection_timestamp', ''),
                        confidence=fall_data.get('confidence', 0.0),
                        torso_angle=fall_data.get('torso_angle', 0.0),
                        posture=fall_data.get('posture', ''),
                        frame_number=fall_data.get('frame_number', 0),
                        fall_frame_path=fall_frame_path,
                        vision_analysis_completed=True,
                        vision_analysis_success=analysis_result.get('analysis') is not None,
                        vision_analysis_text=analysis_result.get('analysis', ''),
                        vision_analysis_error=analysis_result.get('error', None)
                    )
                    
                    # Save fall alert log
                    fall_id = fall_data.get('fall_id', datetime.now().strftime('%Y%m%d_%H%M%S'))
                    alert_file = f"output/{fall_id}_fall_alert.json"
                    os.makedirs("output", exist_ok=True)
                    with open(alert_file, 'w') as f:
                        json.dump(fall_alert.model_dump(), f, indent=2)
                    logger.info(f"💾 Single detection alert saved: {alert_file}")
                    
                    # Send notifications
                    if notification_configs:
                        import asyncio
                        import httpx
                        
                        async def send_notifications():
                            async with httpx.AsyncClient(timeout=30) as client:
                                for config in notification_configs:
                                    try:
                                        await client.post(
                                            str(config.endpoint),
                                            json=fall_alert.model_dump(),
                                            headers=config.headers
                                        )
                                        logger.info(f"✅ Single detection notification sent to {config.endpoint}")
                                    except Exception as e:
                                        logger.error(f"❌ Failed to send notification: {str(e)}")
                        
                        asyncio.run(send_notifications())

                except Exception as e:
                    logger.error(f"❌ Error in single detection analysis: {str(e)}")

            threading.Thread(target=run_single_analysis, daemon=True).start()

        # Create fall detector
        fall_detector = FallDetection(
            model=YOLO_MODEL,
            vision_analysis_callback=single_vision_callback
        )
        
        # Run single detection
        result = fall_detector.detect_fall_single(
            camera_index=camera_index,
            display_feed_flag=display_feed_flag,
            save_fall_frame_flag=save_fall_frame_flag,
            max_wait_time=max_wait_time
        )
        
        logger.info(f"Single detection result: {result}")
        
        if result and result.get('fall_detected'):
            return {
                "status": "fall_detected",
                "message": f"Fall detected with {result.get('confidence', 0):.2f} confidence",
                "camera_index": camera_index,
                "device_id": device_id,
                "location": location,
                "fall_detected": True,
                "posture": result.get('posture'),
                "confidence": result.get('confidence'),
                "torso_angle": result.get('torso_angle'),
                "detection_timestamp": result.get('detection_timestamp'),
                "fall_frame_path": result.get('fall_frame_path'),
                "mode": "single_detection",
                "vision_analysis_started": True
            }
        else:
            return {
                "status": "no_fall_detected",
                "message": f"No fall detected within {max_wait_time} seconds",
                "camera_index": camera_index,
                "device_id": device_id,
                "location": location,
                "fall_detected": False,
                "session_duration": result.get('session_duration'),
                "mode": "single_detection",
                "reason": result.get('reason', 'timeout')
            }
        
    except ValueError as e:
        logger.error(f"Camera error: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Camera error: {str(e)}")
    except Exception as e:
        logger.error(f"Error in single fall detection: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Single fall detection error: {str(e)}")


@app.post("/detect-fall-continuous")
async def detect_fall_continuous(
    camera_index: int = Form(0),
    notification_endpoints: str = Form(...),  
    notification_headers: Optional[str] = Form(None),
    device_id: Optional[str] = Form("webcam_camera"),
    location: Optional[str] = Form("Webcam Feed"),
    display_feed_flag: bool = Form(True),
    save_fall_frame_flag: bool = Form(True),
    fall_cooldown: float = Form(5.0),
    max_runtime: Optional[int] = Form(None),  
    api_key: Optional[str] = Form(None)
):
    """
    Continuous fall detection - monitors indefinitely and sends notifications for each fall.
    """
    if YOLO_MODEL is None:
        raise HTTPException(status_code=500, detail="YOLO model not loaded")
    
    # Validate API key for vision analysis
    api_key_to_use = api_key or os.getenv('GEMINI_API_KEY')
    if not api_key_to_use:
        raise HTTPException(status_code=400, detail="API key required for vision analysis.")
    
    # Parse notification endpoints
    try:
        endpoints = json.loads(notification_endpoints)
        if not isinstance(endpoints, list):
            endpoints = [endpoints]
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON format for notification_endpoints")
    
    # Parse headers
    headers = {"Content-Type": "application/json"}
    if notification_headers:
        try:
            headers.update(json.loads(notification_headers))
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="Invalid JSON format for notification_headers")
    
    # Create notification configs
    notification_configs = []
    for endpoint in endpoints:
        notification_configs.append(NotificationConfig(
            endpoint=endpoint,
            headers=headers
        ))
    
    try:
        logger.info(f"Starting continuous fall detection on camera {camera_index} (cooldown: {fall_cooldown}s)")
        
        # Create vision analysis callback for continuous detection
        def continuous_vision_callback(fall_frame_path: str, fall_data: Dict):
            import threading
            
            def run_continuous_analysis():
                try:
                    analyzer = VisionAnalyzer()
                    logger.info(f"🔍 Starting vision analysis for continuous detection: {fall_frame_path}")
                    
                    analysis_result = analyzer.analyze_fall_frame(fall_frame_path, api_key_to_use)

                    # Create comprehensive fall alert
                    fall_alert = FallAlert(
                        message=f"Fall #{fall_data.get('fall_number', 1)} detected with {fall_data.get('confidence', 0):.2f} confidence",
                        device_id=device_id,
                        location=location,
                        camera_index=camera_index,
                        source=fall_data.get('source', 'webcam'),
                        fall_detected=fall_data.get('fall_detected', True),
                        fall_id=fall_data.get('fall_id', ''),
                        fall_number=fall_data.get('fall_number', 1),
                        detection_timestamp=fall_data.get('detection_timestamp', ''),
                        confidence=fall_data.get('confidence', 0.0),
                        frame_number=fall_data.get('frame_number', 0),
                        torso_angle=fall_data.get('torso_angle', 0.0),
                        posture=fall_data.get('posture', ''),
                        fall_frame_path=fall_frame_path,
                        vision_analysis_completed=True,
                        vision_analysis_success=analysis_result.get('analysis') is not None,
                        vision_analysis_text=analysis_result.get('analysis', ''),
                        vision_analysis_error=analysis_result.get('error', None)
                    )
                    
                    # Save comprehensive log
                    fall_id = fall_data.get('fall_id', datetime.now().strftime('%Y%m%d_%H%M%S'))
                    alert_file = f"output/{fall_id}_comprehensive_log.json"
                    os.makedirs("output", exist_ok=True)
                    with open(alert_file, 'w') as f:
                        json.dump(fall_alert.model_dump(), f, indent=2)
                    logger.info(f"💾 Continuous detection alert saved: {alert_file}")
                    
                    # Send notifications
                    if notification_configs:
                        import asyncio
                        import httpx
                        
                        async def send_notifications():
                            async with httpx.AsyncClient(timeout=30) as client:
                                for config in notification_configs:
                                    try:
                                        await client.post(
                                            str(config.endpoint),
                                            json=fall_alert.model_dump(),
                                            headers=config.headers
                                        )
                                        logger.info(f"✅ Continuous detection notification sent to {config.endpoint}")
                                    except Exception as e:
                                        logger.error(f"❌ Failed to send notification: {str(e)}")
                        
                        asyncio.run(send_notifications())

                except Exception as e:
                    logger.error(f"❌ Error in continuous detection analysis: {str(e)}")

            threading.Thread(target=run_continuous_analysis, daemon=True).start()

        # Create fall detector
        fall_detector = FallDetection(
            model=YOLO_MODEL,
            vision_analysis_callback=continuous_vision_callback
        )
        
        # Run continuous detection
        result = fall_detector.detect_fall_continuous(
            camera_index=camera_index,
            display_feed_flag=display_feed_flag,
            save_fall_frame_flag=save_fall_frame_flag,
            fall_cooldown=fall_cooldown,
            max_runtime=max_runtime
        )
        
        logger.info(f"Continuous detection session ended: {result}")
        
        return {
            "status": "session_completed",
            "message": f"Continuous monitoring session completed - {result.get('total_falls_detected', 0)} falls detected",
            "camera_index": camera_index,
            "device_id": device_id,
            "location": location,
            "session_completed": True,
            "total_falls_detected": result.get('total_falls_detected', 0),
            "session_duration": result.get('session_duration', 0),
            "mode": "continuous_detection",
            "notifications_sent": result.get('total_falls_detected', 0) > 0
        }
        
    except ValueError as e:
        logger.error(f"Camera error: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Camera error: {str(e)}")
    except Exception as e:
        logger.error(f"Error in continuous fall detection: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Continuous fall detection error: {str(e)}")


@app.post("/detect-fall-video")
async def detect_fall_video(
    file: UploadFile = File(...),
    notification_endpoints: str = Form(...),  
    notification_headers: Optional[str] = Form(None),
    device_id: Optional[str] = Form("video_device"),
    location: Optional[str] = Form("Video Analysis"),
    display_feed_flag: bool = Form(True),
    save_fall_frame_flag: bool = Form(True),
    api_key: Optional[str] = Form(None)
):
    """
    Video file fall detection - analyzes uploaded video file for falls.
    Returns immediately after detecting the first fall or end of video.
    """
    if YOLO_MODEL is None:
        raise HTTPException(status_code=500, detail="YOLO model not loaded")
    
    # Validate API key for vision analysis
    api_key_to_use = api_key or os.getenv('GEMINI_API_KEY')
    if not api_key_to_use:
        raise HTTPException(status_code=400, detail="API key required for vision analysis.")
    
    # Validate file format
    if not file.filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm')):
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format. Supported: mp4, avi, mov, mkv, wmv, flv, webm"
        )
    
    # Parse notification endpoints
    try:
        endpoints = json.loads(notification_endpoints)
        if not isinstance(endpoints, list):
            endpoints = [endpoints]
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON format for notification_endpoints")
    
    # Parse headers
    headers = {"Content-Type": "application/json"}
    if notification_headers:
        try:
            headers.update(json.loads(notification_headers))
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="Invalid JSON format for notification_headers")
    
    # Create notification configs
    notification_configs = []
    for endpoint in endpoints:
        notification_configs.append(NotificationConfig(
            endpoint=endpoint,
            headers=headers
        ))
    
    # Save uploaded file temporarily
    temp_dir = tempfile.mkdtemp()
    temp_video_path = os.path.join(temp_dir, file.filename)
    
    try:
        with open(temp_video_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        logger.info(f"Starting video fall detection for file: {file.filename}")
        
        # Create vision analysis callback for video detection
        def video_vision_callback(fall_frame_path: str, fall_data: Dict):
            import threading
            
            def run_video_analysis():
                try:
                    analyzer = VisionAnalyzer()
                    logger.info(f"🔍 Starting vision analysis for video detection: {fall_frame_path}")
                    
                    analysis_result = analyzer.analyze_fall_frame(fall_frame_path, api_key_to_use)

                    # Create comprehensive fall alert
                    fall_alert = FallAlert(
                        message=f"Fall detected in video '{file.filename}' at {fall_data.get('video_time_position', 0):.1f}s with {fall_data.get('confidence', 0):.2f} confidence",
                        device_id=device_id,
                        location=location,
                        camera_index=-1,  # Video file doesn't have camera index
                        source=fall_data.get('source', 'video_file'),
                        fall_detected=fall_data.get('fall_detected', True),
                        fall_id=fall_data.get('fall_id', ''),
                        fall_number=fall_data.get('fall_number', 1),
                        detection_timestamp=fall_data.get('detection_timestamp', ''),
                        confidence=fall_data.get('confidence', 0.0),
                        frame_number=fall_data.get('frame_number', 0),
                        torso_angle=fall_data.get('torso_angle', 0.0),
                        posture=fall_data.get('posture', ''),
                        fall_frame_path=fall_frame_path,
                        vision_analysis_completed=True,
                        vision_analysis_success=analysis_result.get('analysis') is not None,
                        vision_analysis_text=analysis_result.get('analysis', ''),
                        vision_analysis_error=analysis_result.get('error', None)
                    )
                    
                    # Save fall alert log
                    fall_id = fall_data.get('fall_id', datetime.now().strftime('%Y%m%d_%H%M%S'))
                    alert_file = f"output/{fall_id}_video_fall_alert.json"
                    os.makedirs("output", exist_ok=True)
                    with open(alert_file, 'w') as f:
                        json.dump(fall_alert.model_dump(), f, indent=2)
                    logger.info(f"💾 Video detection alert saved: {alert_file}")
                    
                    # Send notifications
                    if notification_configs:
                        import asyncio
                        import httpx
                        
                        async def send_notifications():
                            async with httpx.AsyncClient(timeout=30) as client:
                                for config in notification_configs:
                                    try:
                                        await client.post(
                                            str(config.endpoint),
                                            json=fall_alert.model_dump(),
                                            headers=config.headers
                                        )
                                        logger.info(f"✅ Video detection notification sent to {config.endpoint}")
                                    except Exception as e:
                                        logger.error(f"❌ Failed to send notification: {str(e)}")
                        
                        asyncio.run(send_notifications())

                except Exception as e:
                    logger.error(f"❌ Error in video detection analysis: {str(e)}")

            threading.Thread(target=run_video_analysis, daemon=True).start()

        # Create fall detector
        fall_detector = FallDetection(
            model=YOLO_MODEL,
            vision_analysis_callback=video_vision_callback
        )
        
        # Run video detection
        result = fall_detector.detect_fall_video(
            video_path=temp_video_path,
            display_feed_flag=display_feed_flag,
            save_fall_frame_flag=save_fall_frame_flag
        )
        
        logger.info(f"Video detection result: {result}")
        
        if result and result.get('fall_detected'):
            return {
                "status": "fall_detected",
                "message": f"Fall detected in video '{file.filename}' at frame {result.get('video_frame_position', 0)} ({result.get('video_time_position', 0):.1f}s)",
                "filename": file.filename,
                "device_id": device_id,
                "location": location,
                "fall_detected": True,
                "posture": result.get('posture'),
                "confidence": result.get('confidence'),
                "torso_angle": result.get('torso_angle'),
                "detection_timestamp": result.get('detection_timestamp'),
                "fall_frame_path": result.get('fall_frame_path'),
                "video_frame_position": result.get('video_frame_position'),
                "video_time_position": result.get('video_time_position'),
                "mode": "video_detection",
                "vision_analysis_started": True
            }
        else:
            return {
                "status": "no_fall_detected",
                "message": f"No fall detected in video '{file.filename}' ({result.get('video_duration', 0):.1f}s)",
                "filename": file.filename,
                "device_id": device_id,
                "location": location,
                "fall_detected": False,
                "session_duration": result.get('session_duration'),
                "video_duration": result.get('video_duration'),
                "total_frames_processed": result.get('total_frames_processed'),
                "mode": "video_detection",
                "reason": result.get('reason', 'no_fall_in_video')
            }
        
    except ValueError as e:
        logger.error(f"Video processing error: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Video processing error: {str(e)}")
    except Exception as e:
        logger.error(f"Error in video fall detection: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Video fall detection error: {str(e)}")
    finally:
        # Clean up temp file
        try:
            shutil.rmtree(temp_dir)
        except Exception as e:
            logger.warning(f"Failed to clean up temp directory: {str(e)}")


if __name__ == "__main__":
    print("🚀 Starting Fall Detection Notification Sender Service...")
    print("📡 Endpoints:")
    print("   Health: http://localhost:8000/health")
    print("   Test: http://localhost:8000/test-notification")
    print("   Single Detection: http://localhost:8000/detect-fall-single")
    print("   Continuous Detection: http://localhost:8000/detect-fall-continuous")
    print("   Video Detection: http://localhost:8000/detect-fall-video")
    print("   Analyze Frame: http://localhost:8000/analyze-frame")

    
    uvicorn.run(
        "notification_sender:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
