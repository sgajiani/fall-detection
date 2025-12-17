#!/usr/bin/env python3
"""
Client script to test the video fall detection endpoint
"""
import requests
import json
import time
import os

def test_video_detection_endpoint(video_file_path):
    """
    Test the /detect-fall-video endpoint with a video file
    """
    print("🎬 Testing Video Fall Detection Endpoint")
    
    # Check if video file exists
    if not os.path.exists(video_file_path):
        print(f"❌ Video file not found: {video_file_path}")
        return False
    
    # API endpoint
    url = "http://localhost:8000/detect-fall-video"
    
    # Request parameters for video detection
    data = {
        "notification_endpoints": json.dumps(["http://localhost:8001/notify"]),
        "device_id": "video_analysis_test",
        "location": "Test Video Analysis",
        "display_feed_flag": True,
        "save_fall_frame_flag": True,
    }
    
    print(f"📡 Sending POST request to: {url}")
    
    try:
        # Prepare file for upload
        with open(video_file_path, 'rb') as video_file:
            files = {'file': (os.path.basename(video_file_path), video_file, 'video/mp4')}
            
            # Send request
            response = requests.post(url, data=data, files=files, timeout=300)  # 5 minute timeout
        
        # print(f"\n📥 Response Status: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print("✅ Success! Response:")
            print(json.dumps(result, indent=2))
            
            # Check results
            fall_detected = result.get("fall_detected", False)
            
            if fall_detected:
                print(f"\n🚨 Fall Detection Results:")
                print(f"   🎯 Fall Detected: YES")
                print(f"   📐 Torso Angle: {result.get('torso_angle', 'N/A')}°")
                print(f"   🎭 Posture: {result.get('posture', 'N/A')}")
                print(f"   🎯 Confidence: {result.get('confidence', 'N/A')}")
                print(f"   🎬 Frame Position: {result.get('video_frame_position', 'N/A')}")
                print(f"   ⏰ Time Position: {result.get('video_time_position', 'N/A'):.1f}s")
                print(f"   🖼️  Fall Frame: {result.get('fall_frame_path', 'N/A')}")
                print(f"   🔍 Vision Analysis: {result.get('vision_analysis_started', False)}")
                print(f"\n🎉 Fall detected in video at {result.get('video_time_position', 0):.1f} seconds!")
            else:
                video_duration = result.get('video_duration', 0)
                frames_processed = result.get('total_frames_processed', 0)
                print(f"\n😌 No Fall Detected:")
                print(f"   ⏱️  Video Duration: {video_duration:.1f} seconds")
                print(f"   🎬 Frames Processed: {frames_processed}")
                print(f"   📊 Analysis Duration: {result.get('session_duration', 0):.1f} seconds")
                print(f"\n😌 No falls detected in the {video_duration:.1f} second video.")
                
        else:
            print(f"❌ Error: {response.status_code}")
            print(response.text)
            
    except requests.exceptions.Timeout:
        print("⏰ Request timed out - video analysis may have taken too long")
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
            "message": "Test notification from video client",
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

def get_video_file_path():
    """
    Get video file path from user input or use default
    """
    # Check for common video files in current directory
    video_files = [
        "input_video.mp4",
    ]
    
    for video_file in video_files:
        if os.path.exists(video_file):
            print(f"\n📹 Found video file: {video_file}")
            return video_file
            # use_file = input(f"Use this file? (y/n): ").lower().strip()
            # if use_file in ['y', 'yes', '']:
            #     return video_file
    
    # Ask user for video file path
    while True:
        video_path = input("\n📹 Enter path to video file (or 'q' to quit): ").strip()
        if video_path.lower() == 'q':
            return None
        if os.path.exists(video_path):
            return video_path
        else:
            print(f"❌ File not found: {video_path}")

if __name__ == "__main__":
    print("🧪 Video Fall Detection Client Test")
    print("=" * 50)
    
    # Test health endpoint first
    if not test_health_endpoint():
        print("\n❌ Cannot proceed - notification_sender service is not running")
        exit(1)
    
    # Test notification listener
    listener_ok = test_notification_listener()
    if not listener_ok:
        print("\n⚠️  Notification listener not available")
    
    # Get video file path
    video_file = get_video_file_path()
    if not video_file:
        print("\n❌ No video file provided. Exiting.")
        exit(1)

    print("🧪 Starting Video Fall Detection")
    test_video_detection_endpoint(video_file)
    
    print("\n✅ Video detection client test completed!")
