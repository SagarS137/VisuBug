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

class AccessibilityModule:
    def __init__(self):
        self.gemini_client = GeminiClient()
        self.image_processor = ImageProcessor()
    
    async def analyze(self, image_data):
        """Analyze accessibility issues in screenshot"""
        try:
            # Convert bytes to PIL Image
            image = Image.open(io.BytesIO(image_data))
            
            # Try Gemini analysis first
            gemini_result = await self._analyze_with_gemini(image)
            
            # Fallback to OpenCV analysis
            opencv_result = self._analyze_with_opencv(image)
            
            # Combine results
            analysis = self._combine_analyses(gemini_result, opencv_result)
            
            # Create annotated image
            annotated_image = self._create_annotated_image(image, analysis['issues'])
            
            # Encode image to base64
            buffer = io.BytesIO()
            annotated_image.save(buffer, format='PNG')
            annotated_b64 = base64.b64encode(buffer.getvalue()).decode()
            
            return {
                'annotated_image': annotated_b64,
                'analysis': analysis,
                'summary': analysis['summary'],
                'report': {
                    'issues_found': len(analysis['issues']),
                    'accessibility_score': analysis['score'],
                    'recommendations': analysis['recommendations'],
                    'issues': analysis['issues']
                }
            }
            
        except Exception as e:
            logger.error(f"Error in accessibility analysis: {str(e)}")
            return self._fallback_response(str(e))
    
    async def _analyze_with_gemini(self, image):
        """Analyze accessibility using Gemini AI"""
        try:
            image_bytes = self.image_processor.pil_to_bytes(image)
            
            prompt = """
            Analyze this screenshot for accessibility issues. Look for:
            - Low contrast text that may be hard to read
            - Very small text that might be difficult for users with visual impairments
            - Missing alt text indicators for images
            - Poor color combinations
            - Elements that might be too close together for touch accessibility
            - Insufficient visual hierarchy
            
            Provide specific locations (bounding boxes) where issues are found and suggest improvements.
            Rate the overall accessibility on a scale of 1-100.
            """
            
            result = await self.gemini_client.analyze_image(image_bytes, prompt)
            return self._parse_gemini_accessibility_result(result)
            
        except Exception as e:
            logger.warning(f"Gemini accessibility analysis failed: {str(e)}")
            return None
    
    def _analyze_with_opencv(self, image):
        """Fallback accessibility analysis using OpenCV"""
        try:
            # Convert to OpenCV format
            cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            issues = []
            
            # Analyze contrast
            contrast_issues = self._detect_low_contrast(cv_image)
            issues.extend(contrast_issues)
            
            # Analyze text size
            text_issues = self._detect_small_text(cv_image)
            issues.extend(text_issues)
            
            return {
                'issues': issues,
                'method': 'opencv_fallback'
            }
            
        except Exception as e:
            logger.error(f"OpenCV accessibility analysis failed: {str(e)}")
            return {'issues': [], 'method': 'failed'}
    
    def _detect_low_contrast(self, cv_image):
        """Detect areas with potentially low contrast"""
        issues = []
        
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
            
            # Calculate local contrast using Laplacian
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            contrast_map = np.abs(laplacian)
            
            # Find low contrast regions
            low_contrast_mask = contrast_map < 30  # Threshold for low contrast
            
            # Find contours of low contrast regions
            low_contrast_uint8 = (low_contrast_mask * 255).astype(np.uint8)
            contours, _ = cv2.findContours(low_contrast_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for i, contour in enumerate(contours):
                if cv2.contourArea(contour) > 500:  # Filter small areas
                    x, y, w, h = cv2.boundingRect(contour)
                    issues.append({
                        'id': f'contrast_{i}',
                        'bbox': [x, y, x+w, y+h],
                        'type': 'low_contrast',
                        'description': 'Potentially low contrast area',
                        'severity': 'medium'
                    })
        
        except Exception as e:
            logger.error(f"Contrast detection failed: {str(e)}")
        
        return issues
    
    def _detect_small_text(self, cv_image):
        """Detect potentially small text areas"""
        issues = []
        
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
            
            # Use MSER to detect text regions
            mser = cv2.MSER_create()
            regions, _ = mser.detectRegions(gray)
            
            for i, region in enumerate(regions):
                if len(region) > 10:  # Filter very small regions
                    x, y, w, h = cv2.boundingRect(region)
                    
                    # Check if region might be small text (height < 16 pixels)
                    if h < 16 and w > 10:
                        issues.append({
                            'id': f'small_text_{i}',
                            'bbox': [x, y, x+w, y+h],
                            'type': 'small_text',
                            'description': 'Potentially small text that may be hard to read',
                            'severity': 'low'
                        })
        
        except Exception as e:
            logger.error(f"Small text detection failed: {str(e)}")
        
        return issues
    
    def _combine_analyses(self, gemini_result, opencv_result):
        """Combine Gemini and OpenCV accessibility results"""
        issues = []
        
        if gemini_result and 'issues' in gemini_result:
            issues.extend(gemini_result['issues'])
        
        if opencv_result and 'issues' in opencv_result:
            # Add OpenCV issues if Gemini didn't find many
            if len(issues) < 3:
                issues.extend(opencv_result['issues'])
        
        # Calculate accessibility score
        score = max(100 - len(issues) * 10, 20)  # Simple scoring
        
        # Generate recommendations
        recommendations = self._generate_recommendations(issues)
        
        summary = f"Accessibility analysis complete. Found {len(issues)} potential issues. "
        summary += f"Accessibility score: {score}/100. "
        if score < 70:
            summary += "Consider addressing the identified issues to improve accessibility."
        
        return {
            'issues': issues,
            'score': score,
            'recommendations': recommendations,
            'summary': summary
        }
    
    def _generate_recommendations(self, issues):
        """Generate accessibility recommendations based on issues found"""
        recommendations = []
        
        contrast_issues = len([i for i in issues if i.get('type') == 'low_contrast'])
        text_issues = len([i for i in issues if i.get('type') == 'small_text'])
        
        if contrast_issues > 0:
            recommendations.append("Increase contrast between text and background colors (aim for 4.5:1 ratio)")
        
        if text_issues > 0:
            recommendations.append("Consider increasing font size for better readability (minimum 16px recommended)")
        
        recommendations.extend([
            "Add alt text for all images",
            "Ensure interactive elements are at least 44px in size",
            "Use semantic HTML elements for better screen reader support"
        ])
        
        return recommendations
    
    def _create_annotated_image(self, image, issues):
        """Create annotated image with accessibility warnings"""
        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)
        
        # Define colors for issue types
        color_map = {
            'low_contrast': 'red',
            'small_text': 'orange',
            'color_only': 'purple',
            'missing_alt': 'blue'
        }
        
        for issue in issues:
            bbox = issue.get('bbox', [0, 0, 100, 100])
            issue_type = issue.get('type', 'unknown')
            color = color_map.get(issue_type, 'red')
            
            # Draw bounding box
            draw.rectangle(bbox, outline=color, width=2)
            
            # Add warning icon or label
            label = f"⚠ {issue_type.replace('_', ' ').title()}"
            draw.text((bbox[0], bbox[1] - 20), label, fill=color)
        
        return annotated
    
    def _parse_gemini_accessibility_result(self, result):
        """Parse Gemini accessibility response"""
        if not result:
            return None
        
        try:
            issues = []
            lines = result.split('\n')
            
            for i, line in enumerate(lines):
                if any(keyword in line.lower() for keyword in ['contrast', 'small', 'text', 'accessibility']):
                    issues.append({
                        'id': f'ai_issue_{i}',
                        'bbox': [50 + i*80, 50, 200 + i*80, 100],  # Placeholder coordinates
                        'type': 'ai_detected_issue',
                        'description': line.strip(),
                        'severity': 'medium'
                    })
            
            return {'issues': issues}
            
        except Exception as e:
            logger.error(f"Error parsing Gemini accessibility result: {str(e)}")
            return None
    
    def _fallback_response(self, error_msg):
        """Return fallback response when analysis fails"""
        return {
            'annotated_image': '',
            'analysis': {'error': error_msg},
            'summary': f"Accessibility analysis failed: {error_msg}",
            'report': {'issues_found': 0, 'error': error_msg}
        }
