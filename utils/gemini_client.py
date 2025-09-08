import os
import logging
from google import genai
from google.genai import types
import asyncio
import base64
import io
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

class GeminiClient:
    """Client for interacting with Gemini AI models"""
    
    def __init__(self):
        self.api_key = os.getenv("GEMINI_API_KEY")
        self.client = None
        
        if self.api_key:
            try:
                self.client = genai.Client(api_key=self.api_key)
                logger.info("Gemini client initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize Gemini client: {str(e)}")
                self.client = None
        else:
            logger.warning("GEMINI_API_KEY not found in environment variables")
    
    async def analyze_image(self, image_bytes, prompt):
        """Analyze a single image with Gemini"""
        if not self.client:
            logger.warning("Gemini client not available, skipping AI analysis")
            return None
        
        try:
            response = await asyncio.get_event_loop().run_in_executor(
                None, 
                self._sync_analyze_image, 
                image_bytes, 
                prompt
            )
            return response
        except Exception as e:
            logger.error(f"Gemini image analysis failed: {str(e)}")
            return None
    
    def _sync_analyze_image(self, image_bytes, prompt):
        """Synchronous image analysis"""
        try:
            response = self.client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[
                    types.Part.from_bytes(
                        data=image_bytes,
                        mime_type="image/jpeg"
                    ),
                    prompt
                ]
            )
            return response.text if response.text else ""
        except Exception as e:
            logger.error(f"Sync image analysis failed: {str(e)}")
            return None
    
    async def analyze_images(self, image1_bytes, image2_bytes, prompt):
        """Analyze two images with Gemini (for comparison)"""
        if not self.client:
            logger.warning("Gemini client not available, skipping AI analysis")
            return None
        
        try:
            response = await asyncio.get_event_loop().run_in_executor(
                None,
                self._sync_analyze_images,
                image1_bytes,
                image2_bytes,
                prompt
            )
            return response
        except Exception as e:
            logger.error(f"Gemini dual image analysis failed: {str(e)}")
            return None
    
    def _sync_analyze_images(self, image1_bytes, image2_bytes, prompt):
        """Synchronous dual image analysis"""
        try:
            response = self.client.models.generate_content(
                model="gemini-2.5-flash-image-preview-nano-banana",
                contents=[
                    types.Part.from_bytes(
                        data=image1_bytes,
                        mime_type="image/jpeg"
                    ),
                    types.Part.from_bytes(
                        data=image2_bytes,
                        mime_type="image/jpeg"
                    ),
                    prompt
                ]
            )
            return response.text if response.text else ""
        except Exception as e:
            logger.error(f"Sync dual image analysis failed: {str(e)}")
            return None
    
    async def analyze_with_structured_output(self, image_bytes, prompt, response_schema=None):
        """Analyze image with structured JSON output"""
        if not self.client:
            logger.warning("Gemini client not available, skipping AI analysis")
            return None
        
        try:
            response = await asyncio.get_event_loop().run_in_executor(
                None,
                self._sync_analyze_structured,
                image_bytes,
                prompt,
                response_schema
            )
            return response
        except Exception as e:
            logger.error(f"Gemini structured analysis failed: {str(e)}")
            return None
    
    def _sync_analyze_structured(self, image_bytes, prompt, response_schema):
        """Synchronous structured analysis"""
        try:
            config = types.GenerateContentConfig(
                response_mime_type="application/json"
            )
            
            if response_schema:
                config.response_schema = response_schema
            
            response = self.client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[
                    types.Part.from_bytes(
                        data=image_bytes,
                        mime_type="image/jpeg"
                    ),
                    prompt
                ],
                config=config
            )
            
            return response.text if response.text else ""
        except Exception as e:
            logger.error(f"Sync structured analysis failed: {str(e)}")
            return None
    
    def is_available(self):
        """Check if Gemini client is available"""
        return self.client is not None
    
    def get_fallback_message(self):
        """Get message to display when Gemini is not available"""
        if not self.api_key:
            return "Gemini API key not configured. Using OpenCV fallback analysis."
        else:
            return "Gemini service temporarily unavailable. Using OpenCV fallback analysis."
