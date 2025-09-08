import cv2
import numpy as np
from PIL import Image
import io
import base64

class ImageProcessor:
    """Utility class for image processing operations"""
    
    def __init__(self):
        pass
    
    def pil_to_bytes(self, pil_image, format='JPEG'):
        """Convert PIL Image to bytes"""
        buffer = io.BytesIO()
        pil_image.save(buffer, format=format)
        return buffer.getvalue()
    
    def bytes_to_pil(self, image_bytes):
        """Convert bytes to PIL Image"""
        return Image.open(io.BytesIO(image_bytes))
    
    def pil_to_cv2(self, pil_image):
        """Convert PIL Image to OpenCV format"""
        return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    
    def cv2_to_pil(self, cv_image):
        """Convert OpenCV image to PIL format"""
        return Image.fromarray(cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB))
    
    def resize_image(self, image, max_width=1024, max_height=1024):
        """Resize image while maintaining aspect ratio"""
        if isinstance(image, np.ndarray):
            height, width = image.shape[:2]
            pil_image = self.cv2_to_pil(image)
        else:
            width, height = image.size
            pil_image = image
        
        # Calculate new dimensions
        ratio = min(max_width / width, max_height / height)
        if ratio < 1:
            new_width = int(width * ratio)
            new_height = int(height * ratio)
            pil_image = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        return pil_image
    
    def encode_image_base64(self, image, format='PNG'):
        """Encode image as base64 string"""
        if isinstance(image, np.ndarray):
            image = self.cv2_to_pil(image)
        
        buffer = io.BytesIO()
        image.save(buffer, format=format)
        return base64.b64encode(buffer.getvalue()).decode()
    
    def decode_image_base64(self, base64_string):
        """Decode base64 string to PIL Image"""
        image_data = base64.b64decode(base64_string)
        return Image.open(io.BytesIO(image_data))
    
    def calculate_image_hash(self, image):
        """Calculate perceptual hash of image for comparison"""
        if isinstance(image, np.ndarray):
            image = self.cv2_to_pil(image)
        
        # Convert to grayscale and resize to 8x8
        gray = image.convert('L').resize((8, 8), Image.Resampling.LANCZOS)
        pixels = list(gray.getdata())
        
        # Calculate average
        avg = sum(pixels) / len(pixels)
        
        # Generate hash based on pixels above/below average
        hash_bits = ''.join(['1' if pixel > avg else '0' for pixel in pixels])
        return hash_bits
    
    def compare_images(self, image1, image2):
        """Compare two images and return similarity score (0-1)"""
        hash1 = self.calculate_image_hash(image1)
        hash2 = self.calculate_image_hash(image2)
        
        # Calculate Hamming distance
        distance = sum(c1 != c2 for c1, c2 in zip(hash1, hash2))
        similarity = 1 - (distance / len(hash1))
        
        return similarity
    
    def extract_text_regions(self, image):
        """Extract potential text regions from image using OpenCV"""
        if isinstance(image, Image.Image):
            cv_image = self.pil_to_cv2(image)
        else:
            cv_image = image
        
        # Convert to grayscale
        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        
        # Use MSER to detect text regions
        mser = cv2.MSER_create()
        regions, _ = mser.detectRegions(gray)
        
        text_regions = []
        for region in regions:
            if len(region) > 10:  # Filter very small regions
                x, y, w, h = cv2.boundingRect(region)
                text_regions.append((x, y, x+w, y+h))
        
        return text_regions
    
    def detect_edges(self, image, low_threshold=50, high_threshold=150):
        """Detect edges in image using Canny edge detection"""
        if isinstance(image, Image.Image):
            cv_image = self.pil_to_cv2(image)
        else:
            cv_image = image
        
        # Convert to grayscale
        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Apply Canny edge detection
        edges = cv2.Canny(blurred, low_threshold, high_threshold)
        
        return edges
    
    def find_contours(self, image):
        """Find contours in image"""
        if isinstance(image, Image.Image):
            cv_image = self.pil_to_cv2(image)
        else:
            cv_image = image
        
        # Convert to grayscale if needed
        if len(cv_image.shape) == 3:
            gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = cv_image
        
        # Find contours
        contours, hierarchy = cv2.findContours(gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        return contours, hierarchy
