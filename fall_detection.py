import os
import time
import math
import numpy as np
import cv2
import mediapipe as mp
from datetime import datetime
from typing import Optional, Dict, Any
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

STANDING_THRESHOLD = 25.0
LYING_THRESHOLD = 65.0
FRAME_SKIP_INTERVAL = 5
MIN_LANDMARK_VISIBILITY = 0.5  # Minimum visibility for key landmarks to be considered reliable
MP_MIN_DETCT_CONF_THRESHOLD = 0.5  # Minimum detection confidence for pose estimation
MP_MIN_TRACK_CONF_THRESHOLD = 0.5  # Minimum tracking confidence for pose estimation
PERSON_DETECT_CONF_THRESHOLD = 0.5  # Minimum confidence for person detection in YOLO
BBOX_MIN_HEIGHT = 50
BBOX_MIN_WIDTH = 30

class FallDetection:
    def __init__(self, 
                 video_path=None, 
                 model=None, 
                 vision_analysis_callback=None):
        
        self.video_path = video_path

        if model is None:
            raise ValueError("YOLO model not provided")
        self.model = model
        
        self.vision_analysis_callback = vision_analysis_callback


    def calculate_angle(self, shoulder_center, hip_center):
        dy = shoulder_center[1] - hip_center[1]
        dx = shoulder_center[0] - hip_center[0]
        angle = math.atan2(dy, dx)
        vertical_deviation_angle = abs(90 - np.degrees(angle))
        return vertical_deviation_angle


    def is_pose_reliable(self, landmarks, threshold=0.5):
        required = [
            mp_pose.PoseLandmark.LEFT_SHOULDER,
            mp_pose.PoseLandmark.RIGHT_SHOULDER,
            mp_pose.PoseLandmark.LEFT_HIP,
            mp_pose.PoseLandmark.RIGHT_HIP]

        for idx in required:
            if landmarks[idx].visibility < threshold:
                return False

        return True


    def classify_posture(self, torso_angle):
        if torso_angle < STANDING_THRESHOLD:
            return "Standing"
        elif torso_angle > LYING_THRESHOLD:
            return "Lying Down"
        else:
            return "Falling"


    def check_fall(self, torso_angle):
        fall = 0
        if torso_angle > STANDING_THRESHOLD and torso_angle < LYING_THRESHOLD:
            fall = 1
        return fall


    def is_detection_ready(self, landmarks, person_bbox, frame_shape, min_visibility=0.5):
        """
        Comprehensive check to determine if detection should proceed.
        """
        critical_landmarks = [
            mp_pose.PoseLandmark.LEFT_SHOULDER,
            mp_pose.PoseLandmark.RIGHT_SHOULDER,
            mp_pose.PoseLandmark.LEFT_HIP,
            mp_pose.PoseLandmark.RIGHT_HIP
        ]
        
        for landmark in critical_landmarks:
            if landmarks[landmark].visibility < min_visibility:
                return False, "Landmarks Unreliable"
                
        return True, "All checks passed"


    def extract_landmark(self, landmarks, person_bbox):
        left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]

        left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
        right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]

        shoulders = [
            (left_shoulder.x * person_bbox.shape[1], left_shoulder.y * person_bbox.shape[0]),
            (right_shoulder.x * person_bbox.shape[1], right_shoulder.y * person_bbox.shape[0])
            ]

        hips = [
                (left_hip.x * person_bbox.shape[1], left_hip.y * person_bbox.shape[0]),
                (right_hip.x * person_bbox.shape[1], right_hip.y * person_bbox.shape[0])
                ]

        shoulder_center = ((shoulders[0][0] + shoulders[1][0]) / 2, (shoulders[0][1] + shoulders[1][1]) / 2)
        hip_center = ((hips[0][0] + hips[1][0]) / 2, (hips[0][1] + hips[1][1]) / 2)

        left_shoulder_visibility = left_shoulder.visibility
        right_shoulder_visibility = right_shoulder.visibility
        left_hip_visibility = left_hip.visibility
        right_hip_visibility = right_hip.visibility

        landamark_visibility_confidence = min(left_shoulder_visibility, right_shoulder_visibility, left_hip_visibility, right_hip_visibility)

        return shoulder_center, hip_center, landamark_visibility_confidence


    def draw_annotations(self, frame, person_bbox, pose_landmarks, x1, y1, text1=None, text2=None, 
                         color=(255, 255, 255)):
        
        if pose_landmarks and person_bbox is not None:
            mp_drawing.draw_landmarks(person_bbox, pose_landmarks, mp_pose.POSE_CONNECTIONS)
        
        if text1:
            cv2.putText(frame, text1, (x1, y1 - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
        
        if text2:
            cv2.putText(frame, text2, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


    def draw_overlay_text(self, frame, text, position, font_scale=0.6, color=(255, 255, 255), thickness=2):
     
        cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)


    def detect_fall_single(self, camera_index=0, display_feed_flag=True, save_fall_frame_flag=True,
                                 max_wait_time=600):
        """
        Detect a single fall from webcam and return immediately after detection.
        
        Args:
            camera_index (int): Camera index (0 for default camera, 1 for external, etc.)
            display_feed_flag (bool): Whether to display the live camera feed with annotations
            save_fall_frame_flag (bool): Whether to save frames when falls are detected
            max_wait_time (int): Maximum time to wait for a fall in seconds (default: 10 minutes)
            
        Returns:
            dict: Fall detection result when a fall is detected, or timeout result
        """
        if save_fall_frame_flag:
            output_dir = "output"
            os.makedirs(output_dir, exist_ok=True)
        
        # Initialize camera
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise ValueError(f"Could not open camera with index {camera_index}")
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_cntr = 0
        start_time = time.time()
        last_known_confidence = 0.0

        with mp_pose.Pose(min_detection_confidence=MP_MIN_DETCT_CONF_THRESHOLD,
                          min_tracking_confidence=MP_MIN_TRACK_CONF_THRESHOLD) as pose:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    print("❌ Failed to read from camera")
                    break
                
                frame_cntr += 1
                current_time = time.time()
                
                # Check max wait time
                if (current_time - start_time) > max_wait_time:
                    print(f"Max wait time of {max_wait_time} seconds reached - no fall detected")
                    break
                
                # Process every Nth frame
                if frame_cntr % FRAME_SKIP_INTERVAL != 0:
                    if display_feed_flag:
                        # Add status overlay on skipped frames
                        runtime = current_time - start_time
                        cv2.putText(frame, f"Runtime: {runtime:.1f}s | Falls: 0", 
                                  (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                        cv2.imshow('Single Fall Detection', frame)
                    continue
                
                # Run YOLO detection
                results = self.model(frame)
                
                for result in results:
                    if hasattr(result.boxes, 'conf') and len(result.boxes.xyxy) > 0:
                        for bbox, cls, conf in zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf):

                            if int(cls) == 0 and float(conf) >= PERSON_DETECT_CONF_THRESHOLD: 
                                x1, y1, x2, y2 = map(int, bbox)
                                person_bbox = frame[y1:y2, x1:x2]
                                
                                # Skip if bbox is too small
                                if person_bbox.shape[0] < BBOX_MIN_HEIGHT or person_bbox.shape[1] < BBOX_MIN_WIDTH:
                                    continue
                                
                                person_bbox_rgb = cv2.cvtColor(person_bbox, cv2.COLOR_BGR2RGB)
                                person_results = pose.process(person_bbox_rgb)
                                pose_landmarks = person_results.pose_landmarks
                                
                                if pose_landmarks:
                                    landmarks = pose_landmarks.landmark

                                    # Pose detection reliability check 
                                    is_ready, reason = self.is_detection_ready(landmarks, person_bbox, frame.shape, min_visibility=MIN_LANDMARK_VISIBILITY)
                                    
                                    if is_ready:
                                        shoulder_center, hip_center, last_known_confidence = self.extract_landmark(landmarks, person_bbox)
                                        torso_angle = self.calculate_angle(hip_center, shoulder_center)
                                        fall = self.check_fall(torso_angle)
                                        posture = self.classify_posture(torso_angle)
                                        
                                        # Draw annotations on the frame
                                        if display_feed_flag:
                                            self.draw_annotations(frame, person_bbox, pose_landmarks, x1, y1, 
                                                                f"Posture: {posture}", 
                                                                f"Angle: {torso_angle:.2f}deg")

                                            color = (0, 0, 255) if fall == 1 else (0, 255, 0)  # Red for fall, green for normal
                                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                                            
                                            # Show confidence
                                            cv2.putText(frame, f"Conf: {last_known_confidence:.2f}", 
                                                      (x1, y1 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                                        
                                        # Check for fall - return immediately when detected
                                        if fall == 1:
                                            fall_frame_path = None
                                            if save_fall_frame_flag:
                                                fall_id = datetime.now().strftime("%Y%m%d%H%M%S")
                                                fall_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                                                fall_filename = f"{fall_id}_fall.jpg"
                                                fall_frame_path = os.path.join(output_dir, fall_filename)
                                                cv2.imwrite(fall_frame_path, frame)
                                                print(f"Fall detected! Frame saved to: {fall_frame_path}")
                                            
                                            fall_result = {
                                                'fall_detected': True,
                                                'fall_number': 1,
                                                'fall_id': fall_id,  
                                                'posture': posture,
                                                'confidence': round(last_known_confidence, 2),
                                                'frame_number': frame_cntr,
                                                'torso_angle': round(torso_angle, 2),
                                                'detection_timestamp': fall_time,
                                                'fall_frame_path': fall_frame_path,
                                                'camera_index': camera_index,
                                                'source': 'webcam',
                                                'mode': 'single_detection'
                                            }
                                            
                                            # Trigger vision analysis callback if provided
                                            if self.vision_analysis_callback and fall_frame_path:
                                                self.vision_analysis_callback(fall_frame_path, fall_result)
                                            
                                            # Show fall alert on display
                                            if display_feed_flag:
                                                cv2.putText(frame, "FALL DETECTED!", (50, 100), 
                                                          cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                                                cv2.imshow('Single Fall Detection', frame)
                                                cv2.waitKey(2000)  # Show for 2 seconds
                                            
                                            # Clean up and return result immediately
                                            cap.release()
                                            if display_feed_flag:
                                                cv2.destroyAllWindows()
                                            return fall_result
                                            
                                    else:
                                        # Draw annotation showing detection was skipped
                                        if display_feed_flag:
                                            self.draw_annotations(frame, person_bbox, pose_landmarks, x1, y1, 
                                                                f"Skipped: {reason[:20]}", 
                                                                color=(0, 255, 255))
                
                # Add status overlay
                if display_feed_flag:
                    runtime = current_time - start_time
                    remaining_time = max_wait_time - runtime
                    cv2.putText(frame, f"Runtime: {runtime:.1f}s", 
                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    cv2.putText(frame, f"Time remaining: {remaining_time:.1f}s", 
                              (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    cv2.putText(frame, f"Frame: {frame_cntr} | Mode: Single Detection", 
                              (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
                    # Show live feed
                    cv2.imshow('Single Fall Detection', frame)
                
                # Handle keyboard input
                if display_feed_flag:
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):  # Quit
                        print("Exiting single fall detection...")
                        break
        
        # Clean up - no fall detected within time limit
        cap.release()
        if display_feed_flag:
            cv2.destroyAllWindows()
        
        session_duration = time.time() - start_time
        print(f"Single fall detection session ended. No fall detected within {max_wait_time} seconds.")
        
        return {
            'fall_detected': False,
            'session_duration': session_duration,
            'camera_index': camera_index,
            'source': 'webcam',
            'mode': 'single_detection',
            'reason': 'timeout'
        }

    def detect_fall_continuous(self, camera_index=0, display_feed_flag=True, save_fall_frame_flag=True,
                                     max_runtime=None, fall_cooldown=5.0):
        """
        Continuously monitor for falls from webcam until stopped.
        
        Args:
            camera_index (int): Camera index (0 for default camera, 1 for external, etc.)
            display_feed_flag (bool): Whether to display the live camera feed with annotations
            save_fall_frame_flag (bool): Whether to save frames when falls are detected
            max_runtime (int): Maximum runtime in seconds (None for unlimited)
            fall_cooldown (float): Minimum seconds between fall detections to avoid spam
            
        Returns:
            dict: Session summary with total falls detected and duration
        """
        if save_fall_frame_flag:
            output_dir = "output"
            os.makedirs(output_dir, exist_ok=True)
        
        # Initialize camera
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise ValueError(f"Could not open camera with index {camera_index}")
        
        # Set camera properties for better performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_cntr = 0
        start_time = time.time()
        last_known_confidence = 0.0
        last_fall_time = 0  
        fall_count = 0  

        with mp_pose.Pose(min_detection_confidence=MP_MIN_DETCT_CONF_THRESHOLD,
                          min_tracking_confidence=MP_MIN_TRACK_CONF_THRESHOLD) as pose:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    print("❌ Failed to read from camera")
                    break
                
                frame_cntr += 1
                current_time = time.time()
                
                # Check max runtime
                if max_runtime and (current_time - start_time) > max_runtime:
                    print(f"Max runtime of {max_runtime} seconds reached")
                    break
                
                # Process every other frame for performance
                if frame_cntr % FRAME_SKIP_INTERVAL != 0:
                    if display_feed_flag:
                        runtime = current_time - start_time
                        cv2.putText(frame, f"Runtime: {runtime:.1f}s | Falls: {fall_count}", 
                                  (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                        cv2.imshow('Continuous Fall Detection', frame)
                    continue
                
                # Run YOLO detection
                results = self.model(frame)
                
                for result in results:
                    if hasattr(result.boxes, 'conf') and len(result.boxes.xyxy) > 0:
                        for bbox, cls, conf in zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf):
                            if int(cls) == 0 and float(conf) >= PERSON_DETECT_CONF_THRESHOLD:
                                x1, y1, x2, y2 = map(int, bbox)
                                person_bbox = frame[y1:y2, x1:x2]
                                
                                # Skip if bbox is too small
                                if person_bbox.shape[0] < BBOX_MIN_HEIGHT or person_bbox.shape[1] < BBOX_MIN_WIDTH:
                                    continue
                                
                                person_bbox_rgb = cv2.cvtColor(person_bbox, cv2.COLOR_BGR2RGB)
                                person_results = pose.process(person_bbox_rgb)
                                pose_landmarks = person_results.pose_landmarks
                                
                                if pose_landmarks:
                                    landmarks = pose_landmarks.landmark

                                    # Pose detection reliability check 
                                    is_ready, reason = self.is_detection_ready(landmarks, person_bbox, frame.shape, min_visibility=MIN_LANDMARK_VISIBILITY)

                                    if is_ready:
                                        shoulder_center, hip_center, last_known_confidence = self.extract_landmark(landmarks, person_bbox)
                                        torso_angle = self.calculate_angle(hip_center, shoulder_center)
                                        fall = self.check_fall(torso_angle)
                                        posture = self.classify_posture(torso_angle)
                                        
                                        # Draw annotations on the frame
                                        if display_feed_flag:
                                            self.draw_annotations(frame, person_bbox, pose_landmarks, x1, y1, 
                                                                f"Posture: {posture}", 
                                                                f"Angle: {torso_angle:.2f}deg")

                                            color = (0, 0, 255) if fall == 1 else (0, 255, 0)  # Red for fall, green for normal
                                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                                            
                                            # Show confidence
                                            cv2.putText(frame, f"Conf: {last_known_confidence:.2f}", 
                                                      (x1, y1 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                                        
                                        # Check for fall with cooldown 
                                        can_detect_fall = True
                                        if (current_time - last_fall_time) < fall_cooldown:
                                            can_detect_fall = False
                                        
                                        if fall == 1 and can_detect_fall:
                                            fall_count += 1
                                            last_fall_time = current_time
                                            
                                            # Save fall frame if requested
                                            fall_frame_path = None
                                            if save_fall_frame_flag:
                                                fall_id = datetime.now().strftime("%Y%m%d%H%M%S")
                                                fall_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                                                fall_filename = f"{fall_id}_fall.jpg"
                                                fall_frame_path = os.path.join(output_dir, fall_filename)
                                                cv2.imwrite(fall_frame_path, frame)
                                                print(f"Fall #{fall_count} frame saved to: {fall_frame_path}")
                                            
                                            fall_result = {
                                                'fall_detected': True,
                                                'fall_number': fall_count,
                                                'fall_id': fall_id,  
                                                'posture': posture,
                                                'confidence': round(last_known_confidence, 2),
                                                'frame_number': frame_cntr,
                                                'torso_angle': round(torso_angle, 2),
                                                'detection_timestamp': fall_time,
                                                'fall_frame_path': fall_frame_path,
                                                'camera_index': camera_index,
                                                'source': 'webcam',
                                                'mode': 'continuous_detection'
                                            }
                                            
                                            # Trigger vision analysis callback if provided
                                            if self.vision_analysis_callback and fall_frame_path:
                                                self.vision_analysis_callback(fall_frame_path, fall_result)
                                            
                                            # Show fall alert on display
                                            if display_feed_flag:
                                                cv2.putText(frame, f"FALL #{fall_count} DETECTED!", (50, 100), 
                                                          cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                                        
                                        elif fall == 1 and not can_detect_fall:
                                            # Still in cooldown period
                                            if display_feed_flag:
                                                cooldown_remaining = fall_cooldown - (current_time - last_fall_time)
                                                cv2.putText(frame, f"Cooldown: {cooldown_remaining:.1f}s", (50, 130), 
                                                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                                    else:
                                        # Draw annotation showing detection was skipped
                                        if display_feed_flag:
                                            self.draw_annotations(frame, person_bbox, pose_landmarks, x1, y1, 
                                                                f"Skipped: {reason[:20]}", 
                                                                color=(0, 255, 255))
                
                # Add status overlay
                if display_feed_flag:
                    runtime = current_time - start_time
                    cv2.putText(frame, f"Runtime: {runtime:.1f}s | Falls: {fall_count}", 
                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                    if last_fall_time > 0:
                        time_since_last_fall = current_time - last_fall_time
                        cv2.putText(frame, f"Last fall: {time_since_last_fall:.1f}s ago", 
                                  (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
                    cv2.putText(frame, f"Frame: {frame_cntr} | Mode: Continuous", 
                              (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
                    # Show live feed
                    cv2.imshow('Continuous Fall Detection', frame)
                
                # Handle keyboard input
                if display_feed_flag:
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):  # Quit
                        print("Exiting continuous fall detection...")
                        break
                    
        
        cap.release()
        if display_feed_flag:
            cv2.destroyAllWindows()
        
        session_duration = time.time() - start_time
        print(f"Continuous fall detection session ended. Total falls detected: {fall_count}")
        
        return {
            'session_completed': True,
            'total_falls_detected': fall_count,
            'session_duration': session_duration,
            'camera_index': camera_index,
            'source': 'webcam',
            'mode': 'continuous_detection'
        }

    def detect_fall_video(self, video_path, display_feed_flag=True, save_fall_frame_flag=True):
        """
        Detect falls in a video file and return immediately after detecting the first fall.
        
        Args:
            video_path (str): Path to the video file
            display_feed_flag (bool): Whether to display the video feed with annotations
            save_fall_frame_flag (bool): Whether to save frames when falls are detected
            
        Returns:
            dict: Fall detection result with video analysis details
        """
        if save_fall_frame_flag:
            output_dir = "output"
            os.makedirs(output_dir, exist_ok=True)
        
        # Initialize video capture
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_duration = total_frames / fps
        
        frame_cntr = 0
        start_time = time.time()
        last_known_confidence = 0.0

        with mp_pose.Pose(min_detection_confidence=MP_MIN_DETCT_CONF_THRESHOLD,
                          min_tracking_confidence=MP_MIN_TRACK_CONF_THRESHOLD) as pose:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break  
                
                frame_cntr += 1
                current_time = time.time()
                
                # Process every Nth frame for performance
                if frame_cntr % FRAME_SKIP_INTERVAL != 0:
                    if display_feed_flag:
                        runtime = current_time - start_time
                        progress = (frame_cntr / total_frames) * 100
                        cv2.putText(frame, f"Progress: {progress:.1f}% | Frame: {frame_cntr}/{total_frames}", 
                                  (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                        cv2.imshow('Video Fall Detection', frame)
                        
                        # Handle keyboard input
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord('q'):  # Quit
                            print("Exiting video fall detection...")
                            break
                    continue
                
                # Run YOLO detection
                results = self.model(frame)
                
                for result in results:
                    if hasattr(result.boxes, 'conf') and len(result.boxes.xyxy) > 0:
                        for bbox, cls, conf in zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf):
                            if int(cls) == 0 and float(conf) >= PERSON_DETECT_CONF_THRESHOLD:  # Person detection
                                x1, y1, x2, y2 = map(int, bbox)
                                person_bbox = frame[y1:y2, x1:x2]
                                
                                # Skip if bbox is too small
                                if person_bbox.shape[0] < BBOX_MIN_HEIGHT or person_bbox.shape[1] < BBOX_MIN_WIDTH:
                                    continue
                                
                                person_bbox_rgb = cv2.cvtColor(person_bbox, cv2.COLOR_BGR2RGB)
                                person_results = pose.process(person_bbox_rgb)
                                pose_landmarks = person_results.pose_landmarks
                                
                                if pose_landmarks:
                                    landmarks = pose_landmarks.landmark

                                    # Pose detection reliability check 
                                    is_ready, reason = self.is_detection_ready(landmarks, person_bbox, frame.shape, min_visibility=MIN_LANDMARK_VISIBILITY)
                                    
                                    if is_ready:
                                        shoulder_center, hip_center, landmark_visibility_confidence = self.extract_landmark(landmarks, person_bbox)
                                        
                                        # Calculate confidence 
                                        last_known_confidence = landmark_visibility_confidence
                                        
                                        torso_angle = self.calculate_angle(hip_center, shoulder_center)
                                        fall = self.check_fall(torso_angle)
                                        posture = self.classify_posture(torso_angle)
                                        
                                        # Draw annotations on the frame
                                        if display_feed_flag:
                                            self.draw_annotations(frame, person_bbox, pose_landmarks, x1, y1, 
                                                                f"Posture: {posture}", 
                                                                f"Angle: {torso_angle:.2f}deg")

                                            color = (0, 0, 255) if fall == 1 else (0, 255, 0)  # Red for fall, green for normal
                                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                                            
                                            # Show confidence
                                            cv2.putText(frame, f"Conf: {last_known_confidence:.2f}", 
                                                      (x1, y1 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                                        
                                        # Check for fall - return immediately when detected
                                        if fall == 1:
                                            fall_frame_path = None
                                            if save_fall_frame_flag:
                                                fall_id = datetime.now().strftime("%Y%m%d%H%M%S")
                                                fall_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                                                fall_filename = f"{fall_id}_video_fall.jpg"
                                                fall_frame_path = os.path.join(output_dir, fall_filename)
                                                cv2.imwrite(fall_frame_path, frame)
                                                print(f"Fall detected in video! Frame saved to: {fall_frame_path}")
                                            
                                            fall_result = {
                                                'fall_detected': True,
                                                'fall_id': fall_id if save_fall_frame_flag else datetime.now().strftime("%Y%m%d%H%M%S"),
                                                'fall_number': 1,
                                                'posture': posture,
                                                'confidence': round(last_known_confidence, 2),
                                                'frame_number': frame_cntr,
                                                'torso_angle': round(torso_angle, 2),
                                                'detection_timestamp': fall_time if save_fall_frame_flag else datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                                                'fall_frame_path': fall_frame_path,
                                                'video_path': video_path,
                                                'video_frame_position': frame_cntr,
                                                'video_time_position': frame_cntr / fps,
                                                'source': 'video_file',
                                                'mode': 'video_detection'
                                            }
                                            
                                            # Trigger vision analysis callback if provided
                                            if self.vision_analysis_callback and fall_frame_path:
                                                self.vision_analysis_callback(fall_frame_path, fall_result)
                                            
                                            # Clean up
                                            cap.release()
                                            if display_feed_flag:
                                                cv2.destroyAllWindows()
                                            
                                            session_duration = time.time() - start_time
                                            fall_result['session_duration'] = session_duration
                                            return fall_result
                                    else:
                                        # Draw annotation showing detection was skipped
                                        if display_feed_flag:
                                            self.draw_annotations(frame, person_bbox, pose_landmarks, x1, y1, 
                                                                f"Skipped: {reason[:20]}", 
                                                                color=(0, 255, 255))
                
                # Add comprehensive status overlay
                if display_feed_flag:
                    runtime = current_time - start_time
                    progress = (frame_cntr / total_frames) * 100
                    cv2.putText(frame, f"Progress: {progress:.1f}% | Frame: {frame_cntr}/{total_frames}", 
                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    cv2.putText(frame, f"Runtime: {runtime:.1f}s | Video: {video_duration:.1f}s", 
                              (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    cv2.putText(frame, f"Source: Video File | Mode: Single Detection", 
                              (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
                    # Show video feed
                    cv2.imshow('Video Fall Detection', frame)
                
                # Handle keyboard input
                if display_feed_flag:
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):  # Quit
                        print("Exiting video fall detection...")
                        break
        
        # Clean up - no fall detected in entire video
        cap.release()
        if display_feed_flag:
            cv2.destroyAllWindows()
        
        session_duration = time.time() - start_time
        print(f"Video fall detection completed. No fall detected in {video_duration:.1f}s video.")
        
        return {
            'fall_detected': False,
            'session_duration': session_duration,
            'video_path': video_path,
            'total_frames_processed': frame_cntr,
            'video_duration': video_duration,
            'source': 'video_file',
            'mode': 'video_detection',
            'reason': 'no_fall_in_video'
        }

