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

class BugSnapModule:
    def __init__(self):
        self.gemini_client = GeminiClient()
        self.image_processor = ImageProcessor()
    
    async def analyze(self, image_data):
        """Analyze screenshot for UI bugs and issues"""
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
            annotated_image = self._create_annotated_image(image, analysis['bugs'])
            
            # Encode image to base64
            buffer = io.BytesIO()
            annotated_image.save(buffer, format='PNG')
            annotated_b64 = base64.b64encode(buffer.getvalue()).decode()
            
            return {
                'annotated_image': annotated_b64,
                'analysis': analysis,
                'summary': analysis['summary'],
                'report': {
                    'bugs_found': len(analysis['bugs']),
                    'bug_categories': analysis['categories'],
                    'priority_issues': analysis['priority_issues'],
                    'bugs': analysis['bugs']
                }
            }
            
        except Exception as e:
            logger.error(f"Error in BugSnap analysis: {str(e)}")
            return self._fallback_response(str(e))
    
    async def _analyze_with_gemini(self, image):
        """Analyze UI bugs using Gemini AI"""
        try:
            image_bytes = self.image_processor.pil_to_bytes(image)
            
            prompt = """
            Analyze this screenshot for UI bugs and issues. Look for:
            - Overlapping elements that shouldn't overlap
            - Cropped or cut-off text
            - Misaligned elements
            - Elements outside their containers
            - Broken layouts
            - Missing or malformed UI components
            - Inconsistent spacing or padding
            - Elements that appear to be incorrectly positioned
            
            For each issue found, provide:
            - Exact location (bounding box coordinates)
            - Type of issue
            - Severity level (low, medium, high)
            - Brief description of the problem
            - Suggested fix
            """
            
            result = await self.gemini_client.analyze_image(image_bytes, prompt)
            return self._parse_gemini_bugsnap_result(result)
            
        except Exception as e:
            logger.warning(f"Gemini BugSnap analysis failed: {str(e)}")
            return None
    
    def _analyze_with_opencv(self, image):
        """Fallback bug detection using OpenCV"""
        try:
            # Convert to OpenCV format
            cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            bugs = []
            
            # Detect overlapping elements
            overlap_bugs = self._detect_overlaps(cv_image)
            bugs.extend(overlap_bugs)
            
            # Detect cropped text
            cropped_bugs = self._detect_cropped_text(cv_image)
            bugs.extend(cropped_bugs)
            
            # Detect alignment issues
            alignment_bugs = self._detect_alignment_issues(cv_image)
            bugs.extend(alignment_bugs)
            
            return {
                'bugs': bugs,
                'method': 'opencv_fallback'
            }
            
        except Exception as e:
            logger.error(f"OpenCV BugSnap analysis failed: {str(e)}")
            return {'bugs': [], 'method': 'failed'}
    
    def _detect_overlaps(self, cv_image):
        """Detect potentially overlapping UI elements"""
        bugs = []
        
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
            
            # Find edges
            edges = cv2.Canny(gray, 50, 150)
            
            # Find contours
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Check for overlapping rectangular regions
            rectangles = []
            for contour in contours:
                if cv2.contourArea(contour) > 1000:  # Filter small contours
                    x, y, w, h = cv2.boundingRect(contour)
                    rectangles.append((x, y, x+w, y+h))
            
            # Check for overlaps
            for i, rect1 in enumerate(rectangles):
                for j, rect2 in enumerate(rectangles[i+1:], i+1):
                    if self._rectangles_overlap(rect1, rect2):
                        # Calculate overlap area
                        overlap_area = self._calculate_overlap_area(rect1, rect2)
                        if overlap_area > 500:  # Significant overlap
                            bugs.append({
                                'id': f'overlap_{i}_{j}',
                                'bbox': rect1,
                                'type': 'element_overlap',
                                'description': 'Elements appear to be overlapping',
                                'severity': 'medium'
                            })
        
        except Exception as e:
            logger.error(f"Overlap detection failed: {str(e)}")
        
        return bugs
    
    def _detect_cropped_text(self, cv_image):
        """Detect text that appears to be cropped"""
        bugs = []
        
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
            
            # Use EAST text detector or simple contour detection
            # For simplicity, using contour detection
            edges = cv2.Canny(gray, 100, 200)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            height, width = gray.shape
            
            for i, contour in enumerate(contours):
                x, y, w, h = cv2.boundingRect(contour)
                
                # Check if text-like region touches edges (potential cropping)
                if (w > 50 and h > 10 and h < 50):  # Text-like dimensions
                    if (x <= 2 or y <= 2 or x + w >= width - 2 or y + h >= height - 2):
                        bugs.append({
                            'id': f'cropped_text_{i}',
                            'bbox': [x, y, x+w, y+h],
                            'type': 'cropped_text',
                            'description': 'Text appears to be cut off at edge',
                            'severity': 'high'
                        })
        
        except Exception as e:
            logger.error(f"Cropped text detection failed: {str(e)}")
        
        return bugs
    
    def _detect_alignment_issues(self, cv_image):
        """Detect potential alignment issues"""
        bugs = []
        
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
            
            # Find vertical and horizontal lines
            vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
            horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))
            
            vertical_lines = cv2.morphologyEx(gray, cv2.MORPH_OPEN, vertical_kernel)
            horizontal_lines = cv2.morphologyEx(gray, cv2.MORPH_OPEN, horizontal_kernel)
            
            # Find contours of lines
            v_contours, _ = cv2.findContours(vertical_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            h_contours, _ = cv2.findContours(horizontal_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Analyze alignment of vertical elements
            v_positions = []
            for contour in v_contours:
                x, y, w, h = cv2.boundingRect(contour)
                if h > 50:  # Significant vertical element
                    v_positions.append(x)
            
            # Check for inconsistent spacing
            if len(v_positions) > 2:
                v_positions.sort()
                spacings = [v_positions[i+1] - v_positions[i] for i in range(len(v_positions)-1)]
                if len(set(spacings)) > len(spacings) * 0.7:  # High variance in spacing
                    bugs.append({
                        'id': 'alignment_vertical',
                        'bbox': [min(v_positions), 0, max(v_positions), gray.shape[0]],
                        'type': 'alignment_issue',
                        'description': 'Inconsistent vertical alignment detected',
                        'severity': 'low'
                    })
        
        except Exception as e:
            logger.error(f"Alignment detection failed: {str(e)}")
        
        return bugs
    
    def _rectangles_overlap(self, rect1, rect2):
        """Check if two rectangles overlap"""
        return not (rect1[2] <= rect2[0] or rect2[2] <= rect1[0] or 
                   rect1[3] <= rect2[1] or rect2[3] <= rect1[1])
    
    def _calculate_overlap_area(self, rect1, rect2):
        """Calculate overlap area between two rectangles"""
        x_overlap = max(0, min(rect1[2], rect2[2]) - max(rect1[0], rect2[0]))
        y_overlap = max(0, min(rect1[3], rect2[3]) - max(rect1[1], rect2[1]))
        return x_overlap * y_overlap
    
    def _combine_analyses(self, gemini_result, opencv_result):
        """Combine Gemini and OpenCV bug detection results"""
        bugs = []
        
        if gemini_result and 'bugs' in gemini_result:
            bugs.extend(gemini_result['bugs'])
        
        if opencv_result and 'bugs' in opencv_result:
            # Add OpenCV bugs if Gemini didn't find many
            if len(bugs) < 3:
                bugs.extend(opencv_result['bugs'])
        
        # Categorize bugs
        categories = {}
        priority_issues = []
        
        for bug in bugs:
            bug_type = bug.get('type', 'unknown')
            categories[bug_type] = categories.get(bug_type, 0) + 1
            
            if bug.get('severity') == 'high':
                priority_issues.append(bug)
        
        summary = f"BugSnap analysis complete. Found {len(bugs)} potential UI issues. "
        if priority_issues:
            summary += f"{len(priority_issues)} high-priority issues require immediate attention."
        elif bugs:
            summary += "Issues found are mostly cosmetic but should be addressed for better UX."
        else:
            summary += "No significant UI issues detected."
        
        return {
            'bugs': bugs,
            'categories': categories,
            'priority_issues': priority_issues,
            'summary': summary
        }
    
    def _create_annotated_image(self, image, bugs):
        """Create annotated image with bug indicators"""
        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)
        
        # Define colors for bug types
        color_map = {
            'element_overlap': 'red',
            'cropped_text': 'orange',
            'alignment_issue': 'yellow',
            'layout_break': 'purple',
            'missing_component': 'blue'
        }
        
        for bug in bugs:
            bbox = bug.get('bbox', [0, 0, 100, 100])
            bug_type = bug.get('type', 'unknown')
            severity = bug.get('severity', 'medium')
            color = color_map.get(bug_type, 'red')
            
            # Adjust line width based on severity
            line_width = 3 if severity == 'high' else 2
            
            # Draw bounding box
            draw.rectangle(bbox, outline=color, width=line_width)
            
            # Add bug icon or label
            icon = "🚨" if severity == 'high' else "⚠️"
            label = f"{icon} {bug_type.replace('_', ' ').title()}"
            draw.text((bbox[0], bbox[1] - 25), label, fill=color)
        
        return annotated
    
    def _parse_gemini_bugsnap_result(self, result):
        """Parse Gemini BugSnap response"""
        if not result:
            return None
        
        try:
            bugs = []
            lines = result.split('\n')
            
            for i, line in enumerate(lines):
                if any(keyword in line.lower() for keyword in ['overlap', 'crop', 'align', 'bug', 'issue']):
                    # Determine severity based on keywords
                    severity = 'high' if any(word in line.lower() for word in ['critical', 'major', 'broken']) else 'medium'
                    
                    bugs.append({
                        'id': f'ai_bug_{i}',
                        'bbox': [50 + i*90, 50, 200 + i*90, 150],  # Placeholder coordinates
                        'type': 'ai_detected_bug',
                        'description': line.strip(),
                        'severity': severity
                    })
            
            return {'bugs': bugs}
            
        except Exception as e:
            logger.error(f"Error parsing Gemini BugSnap result: {str(e)}")
            return None
    
    def _fallback_response(self, error_msg):
        """Return fallback response when analysis fails"""
        return {
            'annotated_image': '',
            'analysis': {'error': error_msg},
            'summary': f"BugSnap analysis failed: {error_msg}",
            'report': {'bugs_found': 0, 'error': error_msg}
        }
