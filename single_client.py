#!/usr/bin/env python3
"""
Client script to test the FastAPI webcam fall detection endpoint
"""
import requests
import json
import time

def test_single_detection_endpoint():
    """
    Test the /detect-fall-single endpoint
    """
    print("\n📷 Testing FastAPI Webcam Single Fall Detection Endpoint")
    
    # API endpoint
    url = "http://localhost:8000/detect-fall-single"  
    
    # Request parameters optimized for single detection
    data = {
        "camera_index": 0,
        "notification_endpoints": json.dumps(["http://localhost:8001/notify"]),
        "device_id": "webcam_test",
        "location": "Test Room",
        "display_feed_flag": True,
        "save_fall_frame_flag": True,
        "max_wait_time": 60,  # Wait up to 1 minute for a fall
    }

    print(f"📡 Sending POST request to: {url}")

    try:
        # Send request
        response = requests.post(url, data=data, timeout=600)  # 10 minute timeout

        # print(f"\n📥 Response Status: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print("✅ Success! Response:")
            print(json.dumps(result, indent=2))
            
            # Check if vision analysis was initiated
            if result.get("vision_analysis_started"):
                print("\n🔍 Vision analysis was successfully initiated!")
            elif result.get("vision_analysis_error"):
                print(f"\n❌ Vision analysis error: {result['vision_analysis_error']}")
            else:
                print("\n⚠️  No vision analysis information in response (may not have detected fall)")
        else:
            print(f"❌ Error: {response.status_code}")
            print(response.text)
            
    except requests.exceptions.Timeout:
        print("⏰ Request timed out - this is normal if no fall was detected within the time limit")
    except requests.exceptions.ConnectionError:
        print("❌ Connection Error - Make sure the notification_sender service is running on port 8000")
    except Exception as e:
        print(f"❌ Error: {e}")

def test_health_endpoint():
    """
    Test the health endpoint to make sure service is running
    """
    print("🏥 Testing Health Endpoint")
    
    try:
        response = requests.get("http://localhost:8000/health")
        if response.status_code == 200:
            result = response.json()
            print("✅ Service is healthy!")
            # print(json.dumps(result, indent=2))
            return True
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to service - make sure notification_sender.py is running on port 8000")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_notification_listener():
    """
    Test if notification listener is running
    """
    print("\n🔔 Testing Notification Listener")
    
    try:
        # Send test notification
        test_data = {
            "event_type": "test",
            "message": "Test notification from webcam client",
            "timestamp": time.time()
        }
        
        response = requests.post("http://localhost:8001/notify", json=test_data)
        if response.status_code == 200:
            print("✅ Notification listener is responding!")
            # print(f"Response: {response.json()}")
            return True
        else:
            print(f"❌ Notification listener error: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to notification listener - make sure notification_listener.py is running on port 8001")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    print("🧪 FastAPI Webcam Fall Detection Client Test")
    print("=" * 50)
    
    # Test health endpoint first
    if not test_health_endpoint():
        print("\n❌ Cannot proceed - notification_sender service is not running")
        exit(1)
    
    # Test notification listener
    listener_ok = test_notification_listener()
    if not listener_ok:
        print("\n⚠️  Notification listener not available")
    
    test_single_detection_endpoint()
    
    print("✅ Client test completed!")
