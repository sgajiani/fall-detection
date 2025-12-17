import base64
import requests
import json
from pathlib import Path
import os
from typing import Optional

class VisionAnalyzer:
    """
    Class to analyze fall detection frames using Google Gemini vision model
    """
    
    def __init__(self):
        """
        Initialize vision analyzer
        """
        pass
        
    def encode_image_to_base64(self, image_path: str) -> str:
        """Convert image to base64 string"""
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    

    def analyze_fall_frame(self, image_path: str, api_key: str) -> dict:
        """
        Analyze fall frame using Google Gemini Vision API
        """
        # Check if image file exists
        if not Path(image_path).exists():
            return {
                "error": f"Image file not found: {image_path}"
            }
        
        try:
            base64_image = self.encode_image_to_base64(image_path)
            endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-pro:generateContent?key={api_key}"
            
            headers = {
                "Content-Type": "application/json"
            }
            
            payload = {
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {
                                "text": (
                                    "Analyze this image where a fall has been detected. Please provide:\n"
                                    "1. Description of what you see\n"
                                    "2. The person's position/posture\n"
                                    "3. Environmental context (indoor/outdoor, furniture, hazards)\n"
                                    "4. Potential cause of the fall\n"
                                    "5. Severity assessment (mild/moderate/severe)\n"
                                    "6. Any immediate safety concerns\n"
                                    "Be specific and clinical in your assessment."
                                )
                            },
                            {
                                "inline_data": {
                                    "mime_type": "image/jpeg",
                                    "data": base64_image
                                }
                            }
                        ]
                    }
                ]
            }
            
            response = requests.post(endpoint, headers=headers, json=payload)
            
            if response.status_code == 200:
                result = response.json()
                analysis = result.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
                return {
                    "analysis": analysis
                }
            else:
                return {
                    "error": f"API Error: {response.status_code} - {response.text}"
                }
                
        except Exception as e:
            return {
                "error": f"Exception: {str(e)}"
            }
