# notification_listener.py
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import uvicorn

app = FastAPI()

@app.post("/notify")
async def receive_notification(request: Request):
    """
    notification listener that receives and logs fall detection alerts with vision analysis
    """
    try:
        data = await request.json()
        event_type = data.get("event_type", "unknown")
        message = data.get("message", "<no message>")
        fall_datetime = data.get("timestamp", "<no timestamp>")
        device_id = data.get("device_id", "unknown")
        location = data.get("location", "unknown")
        fall_detected = data.get("fall_detected", False)
        fall_number = data.get("fall_number", "N/A")
        posture = data.get("posture", "N/A")
        confidence = data.get("confidence", 0.0)
        torso_angle = data.get("torso_angle", 0.0)
        frame_number = data.get("frame_number", 0)
        detection_timestamp = data.get("detection_timestamp", "Unknown")
        fall_frame_path = data.get('fall_frame_path')

        # Handle test notifications quietly
        if event_type == "test":
            print(f"🧪 Test notification received: {message}")
            return JSONResponse(
                status_code=200,
                content={
                    "status": "received",
                    "event_type": event_type,
                    "message": "Test notification processed"
                }
            )
        
        print("\n" + "*" * 50)
        print("🚨 FALL NOTIFICATION RECEIVED")
        print("*" * 50)
        print(f"📩 Message: {message}")
        print(f"🔍 Event type: {event_type}")
        print(f"⏰ Timestamp: {fall_datetime}")
        print(f"📱 Device ID: {device_id}")
        print(f"📍 Location: {location}")
        print(f"📩 Fall Detected: {fall_detected}")
        print(f"📩 Fall Number: {fall_number}")
        print(f"📩 Posture: {posture}")
        print(f"🎯 Confidence: {confidence:.3f}")
        print(f"📐 Torso Angle: {torso_angle:.1f}°")
        print(f"🎬 Frame: {frame_number}")
        print(f"⏰ Detection Time: {detection_timestamp}")
        if fall_frame_path:
            print(f"🖼️ Frame saved: {fall_frame_path}")

        # Vision analysis details
        print(f"\n🔍 VISION ANALYSIS DETAILS:")
        print(f"   Analysis Completed: {data.get('vision_analysis_completed', False)}")
        print(f"   Analysis Success: {data.get('vision_analysis_success', False)}")
            
        if data.get('vision_analysis_text'):
            analysis_text = data.get('vision_analysis_text', '')
            # Show first 300 characters for display
            display_text = analysis_text[:300] + "..." if len(analysis_text) > 300 else analysis_text
            print(f"   🤖 AI Analysis: {display_text}")
            print(f"   📏 Full Analysis Length: {len(analysis_text)} characters")

        if data.get('vision_analysis_error'):
            print(f"   ❌ Analysis Error: {data.get('vision_analysis_error')}")
       
        print("\n" + "*" * 50)
        
        return JSONResponse(
            status_code=200,
            content={
                "status": "received",
                "event_type": event_type,
                "fall_detected": data.get('fall_detected', False),
                "analysis_completed": data.get('vision_analysis_completed', False)
            }
        )
        
    except Exception as e:
        print(f"❌ Error processing notification: {e}")
        return JSONResponse(
            status_code=500,
            content={
                "status": "error", 
                "message": f"Failed to process notification: {str(e)}"
            }
        )
        
    except Exception as e:
        print(f"❌ Error processing notification: {e}")
        return JSONResponse(
            status_code=500,
            content={
                "status": "error", 
                "message": f"Failed to process notification: {str(e)}"
            }
        )

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy", 
        "service": "notification_listener"
    }

@app.get("/")
async def root():
    """Root endpoint with service information"""
    return {
        "service": "Fall Detection Notification Listener",
        "status": "running",
        "endpoints": {
            "notifications": "/notify",
            "health": "/health"
        }
    }

if __name__ == "__main__":
    print("🚀 Starting fall detection notification listener on port 8001...")
    uvicorn.run("notification_listener:app", host="0.0.0.0", port=8001, reload=True)
