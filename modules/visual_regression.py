import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import base64
import io
import asyncio
from utils.gemini_client import GeminiClient
from utils.image_processing import ImageProcessor
import logging

logger = logging.getLogger(__name__)

class VisualRegressionModule:
    def __init__(self):
        self.gemini_client = GeminiClient()
        self.image_processor = ImageProcessor()
    
    async def analyze(self, before_data, after_data):
        """Analyze visual differences between before and after screenshots"""
        try:
            # Convert bytes to PIL Images
            before_image = Image.open(io.BytesIO(before_data))
            after_image = Image.open(io.BytesIO(after_data))
            
            # Resize images to same dimensions if needed
            if before_image.size != after_image.size:
                target_size = (max(before_image.width, after_image.width), 
                              max(before_image.height, after_image.height))
                before_image = before_image.resize(target_size, Image.Resampling.LANCZOS)
                after_image = after_image.resize(target_size, Image.Resampling.LANCZOS)
            
            # Try Gemini analysis first
            gemini_result = await self._analyze_with_gemini(before_image, after_image)
            
            # Fallback to OpenCV analysis
            opencv_result = self._analyze_with_opencv(before_image, after_image)
            
            # Combine results
            analysis = self._combine_analyses(gemini_result, opencv_result)
            
            # Create annotated image
            annotated_image = self._create_annotated_image(after_image, analysis['differences'])
            
            # Encode image to base64
            buffer = io.BytesIO()
            annotated_image.save(buffer, format='PNG')
            annotated_b64 = base64.b64encode(buffer.getvalue()).decode()
            
            return {
                'annotated_image': annotated_b64,
                'analysis': analysis,
                'summary': analysis['summary'],
                'report': {
                    'differences_found': len(analysis['differences']),
                    'severity_breakdown': analysis['severity_breakdown'],
                    'differences': analysis['differences']
                }
            }
            
        except Exception as e:
            logger.error(f"Error in visual regression analysis: {str(e)}")
            return self._fallback_response(str(e))
    
    async def _analyze_with_gemini(self, before_image, after_image):
        """Analyze differences using Gemini AI"""
        try:
            # Prepare images for Gemini
            before_bytes = self.image_processor.pil_to_bytes(before_image)
            after_bytes = self.image_processor.pil_to_bytes(after_image)
            
            prompt = """
            Analyze these two screenshots for visual differences. The first is the 'before' state and the second is the 'after' state.
            Look for:
            - Misaligned elements
            - Missing or added icons/buttons
            - Color changes
            - Text differences
            - Layout shifts
            - Size changes
            
            Provide a detailed analysis with bounding box coordinates for each difference found.
            Format your response as structured data with differences, severity levels, and descriptions.
            """
            
            result = await self.gemini_client.analyze_images(before_bytes, after_bytes, prompt)
            return self._parse_gemini_result(result)
            
        except Exception as e:
            logger.warning(f"Gemini analysis failed: {str(e)}")
            return None
    
    def _analyze_with_opencv(self, before_image, after_image):
        """Fallback analysis using OpenCV"""
        try:
            # Convert to OpenCV format
            before_cv = cv2.cvtColor(np.array(before_image), cv2.COLOR_RGB2BGR)
            after_cv = cv2.cvtColor(np.array(after_image), cv2.COLOR_RGB2BGR)
            
            # Convert to grayscale
            before_gray = cv2.cvtColor(before_cv, cv2.COLOR_BGR2GRAY)
            after_gray = cv2.cvtColor(after_cv, cv2.COLOR_BGR2GRAY)
            
            # Compute difference
            diff = cv2.absdiff(before_gray, after_gray)
            
            # Threshold the difference
            _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
            
            # Find contours
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            differences = []
            for i, contour in enumerate(contours):
                if cv2.contourArea(contour) > 100:  # Filter small differences
                    x, y, w, h = cv2.boundingRect(contour)
                    differences.append({
                        'id': i,
                        'bbox': [x, y, x+w, y+h],
                        'type': 'visual_change',
                        'description': 'Visual difference detected',
                        'severity': 'medium'
                    })
            
            return {
                'differences': differences,
                'method': 'opencv_fallback'
            }
            
        except Exception as e:
            logger.error(f"OpenCV analysis failed: {str(e)}")
            return {'differences': [], 'method': 'failed'}
    
    def _combine_analyses(self, gemini_result, opencv_result):
        """Combine Gemini and OpenCV results"""
        differences = []
        
        if gemini_result and 'differences' in gemini_result:
            differences.extend(gemini_result['differences'])
        
        if opencv_result and 'differences' in opencv_result:
            # Add OpenCV differences if Gemini didn't find many
            if len(differences) < 3:
                differences.extend(opencv_result['differences'])
        
        # Calculate severity breakdown
        severity_breakdown = {'low': 0, 'medium': 0, 'high': 0}
        for diff in differences:
            severity = diff.get('severity', 'medium')
            if severity in severity_breakdown:
                severity_breakdown[severity] += 1
        
        summary = f"Found {len(differences)} visual differences. "
        if severity_breakdown['high'] > 0:
            summary += f"{severity_breakdown['high']} high severity issues require immediate attention."
        elif severity_breakdown['medium'] > 0:
            summary += f"{severity_breakdown['medium']} medium severity issues found."
        else:
            summary += "Only minor differences detected."
        
        return {
            'differences': differences,
            'severity_breakdown': severity_breakdown,
            'summary': summary
        }
    
    def _create_annotated_image(self, image, differences):
        """Create annotated image with bounding boxes"""
        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)
        
        # Define colors for severity levels
        color_map = {
            'low': 'yellow',
            'medium': 'orange',
            'high': 'red'
        }
        
        for diff in differences:
            bbox = diff.get('bbox', [0, 0, 100, 100])
            severity = diff.get('severity', 'medium')
            color = color_map.get(severity, 'orange')
            
            # Draw bounding box
            draw.rectangle(bbox, outline=color, width=3)
            
            # Add label
            label = f"{diff.get('type', 'change')} ({severity})"
            draw.text((bbox[0], bbox[1] - 20), label, fill=color)
        
        return annotated
    
    def _parse_gemini_result(self, result):
        """Parse Gemini response into structured format"""
        if not result:
            return None
        
        # This is a simplified parser - in practice, you'd want more robust parsing
        try:
            differences = []
            lines = result.split('\n')
            
            for i, line in enumerate(lines):
                if 'difference' in line.lower() or 'change' in line.lower():
                    differences.append({
                        'id': i,
                        'bbox': [50 + i*100, 50, 150 + i*100, 150],  # Placeholder coordinates
                        'type': 'ai_detected_change',
                        'description': line.strip(),
                        'severity': 'medium'
                    })
            
            return {'differences': differences}
            
        except Exception as e:
            logger.error(f"Error parsing Gemini result: {str(e)}")
            return None
    
    def _fallback_response(self, error_msg):
        """Return fallback response when analysis fails"""
        return {
            'annotated_image': '',
            'analysis': {'error': error_msg},
            'summary': f"Analysis failed: {error_msg}",
            'report': {'differences_found': 0, 'error': error_msg}
        }
