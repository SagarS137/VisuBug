from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import asyncio
from modules.visual_regression import VisualRegressionModule
from modules.accessibility import AccessibilityModule
from modules.bugsnap import BugSnapModule
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="VisuBug API", description="AI Visual QA Assistant Backend")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize modules
regression_module = VisualRegressionModule()
accessibility_module = AccessibilityModule()
bugsnap_module = BugSnapModule()

@app.get("/")
async def root():
    return {"message": "VisuBug API is running"}

@app.post("/regression")
async def visual_regression(
    before: UploadFile = File(...),
    after: UploadFile = File(...)
):
    """Visual regression detection endpoint"""
    try:
        logger.info("Processing visual regression request")
        
        # Read uploaded files
        before_data = await before.read()
        after_data = await after.read()
        
        # Process with regression module
        result = await regression_module.analyze(before_data, after_data)
        
        logger.info("Visual regression analysis completed")
        return result
        
    except Exception as e:
        logger.error(f"Error in visual regression: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/accessibility")
async def accessibility_audit(
    image: UploadFile = File(...)
):
    """Accessibility audit endpoint"""
    try:
        logger.info("Processing accessibility audit request")
        
        # Read uploaded file
        image_data = await image.read()
        
        # Process with accessibility module
        result = await accessibility_module.analyze(image_data)
        
        logger.info("Accessibility audit completed")
        return result
        
    except Exception as e:
        logger.error(f"Error in accessibility audit: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/bugsnap")
async def bugsnap_debug(
    image: UploadFile = File(...)
):
    """BugSnap debug overlay endpoint"""
    try:
        logger.info("Processing BugSnap request")
        
        # Read uploaded file
        image_data = await image.read()
        
        # Process with bugsnap module
        result = await bugsnap_module.analyze(image_data)
        
        logger.info("BugSnap analysis completed")
        return result
        
    except Exception as e:
        logger.error(f"Error in BugSnap: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
