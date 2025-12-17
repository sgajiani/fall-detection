#!/usr/bin/env python3
import requests
import json
import time

def test_continuous_detection_endpoint():
    """
    Test the /detect-fall-continuous endpoint
    """
    print("\n📷 Testing Continuous Fall Detection Endpoint")
    
    # API endpoint
    url = "http://localhost:8000/detect-fall-continuous"
    
    # Request parameters optimized for continuous detection
    data = {
        "camera_index": 0,
        "notification_endpoints": json.dumps(["http://localhost:8001/notify"]),
        "device_id": "webcam_continuous_test",
        "location": "Test Room - Continuous",
        "display_feed_flag": True,
        "save_fall_frame_flag": True,
        "fall_cooldown": 3.0,  
        # "max_runtime": 120,  # Commented out - no time limit
    }
    
    print(f"📡 Sending POST request to: {url}")
    
    try:
        # Send request
        response = requests.post(url, data=data, timeout=300)
        # print(f"\n📥 Response Status: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print("✅ Success! Response:")
            print(json.dumps(result, indent=2))
            
            # Check session results
            total_falls = result.get("total_falls_detected", 0)
            session_duration = result.get("session_duration", 0)
            
            print(f"\n📊 Session Summary:")
            print(f"   🚨 Total Falls Detected: {total_falls}")
            print(f"   ⏱️  Session Duration: {session_duration:.1f} seconds")
            print(f"   📨 Notifications Sent: {result.get('notifications_sent', False)}")
            
            if total_falls > 0:
                print(f"\n🎉 Great! {total_falls} fall(s) detected during the session!")
            else:
                print(f"\n😌 No falls detected during the {session_duration:.1f} second session.")
                
        else:
            print(f"❌ Error: {response.status_code}")
            print(response.text)
            
    except requests.exceptions.Timeout:
        print("⏰ Request timed out - continuous session may have ended")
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
            "message": "Test notification from continuous webcam client",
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
    print("🧪 Continuous Fall Detection Client Test")
    
    # Test health endpoint first
    if not test_health_endpoint():
        print("\n❌ Cannot proceed - notification_sender service is not running")
        exit(1)
    
    # Test notification listener
    listener_ok = test_notification_listener()
    if not listener_ok:
        print("\n⚠️  Notification listener not available")
    
    print("\n🧪 Starting Continuous Detection Test...")
    print("⚠️  Press 'Q' in the camera feed window to stop the session")
    
    test_continuous_detection_endpoint()
    
    print("✅ Continuous detection client test completed!")
