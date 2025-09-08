# VisuBug - AI Visual QA Assistant

## Overview

VisuBug is an AI-powered visual QA testing application that helps identify UI bugs, accessibility issues, and visual regressions in web applications through image analysis. The system consists of a Streamlit frontend for user interaction and a FastAPI backend that processes images using computer vision techniques and Google's Gemini AI for intelligent analysis.

The application provides three core modules:
- **Visual Regression**: Compares before/after screenshots to detect changes
- **Accessibility Analysis**: Identifies accessibility compliance issues in UI screenshots  
- **BugSnap**: Analyzes screenshots for general UI bugs and layout issues

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Framework**: Streamlit web application
- **UI Pattern**: Single-page application with module selection
- **State Management**: Streamlit session state for maintaining user selections and processing status
- **File Upload**: Direct image upload handling with PIL for client-side processing
- **API Communication**: HTTP requests to FastAPI backend using the requests library

### Backend Architecture
- **Framework**: FastAPI with async/await support
- **Module Pattern**: Separate analysis modules for different QA functions
- **Processing Pipeline**: Dual approach using both AI (Gemini) and traditional computer vision (OpenCV)
- **Error Handling**: Graceful fallback from AI to OpenCV when API is unavailable
- **Response Format**: JSON with base64-encoded annotated images and structured analysis data

### Analysis Architecture
- **Hybrid Approach**: Combines Google Gemini AI analysis with OpenCV-based computer vision
- **Fallback Strategy**: OpenCV analysis when Gemini API is unavailable or fails
- **Result Combination**: Merges AI insights with traditional CV detection for comprehensive analysis
- **Image Processing**: PIL and OpenCV for image manipulation, resizing, and annotation

### Utility Layer
- **GeminiClient**: Handles Google Gemini AI API integration with async support
- **ImageProcessor**: Provides image format conversion, resizing, and encoding utilities
- **Error Resilience**: Graceful degradation when external services are unavailable

## External Dependencies

### AI Services
- **Google Gemini AI**: Primary AI analysis engine for intelligent image understanding
- **Authentication**: API key-based authentication via GEMINI_API_KEY environment variable

### Image Processing Libraries
- **OpenCV**: Computer vision operations and traditional image analysis
- **Pillow (PIL)**: Image manipulation, format conversion, and basic processing
- **NumPy**: Numerical operations for image array processing

### Web Framework Dependencies
- **FastAPI**: Backend API framework with automatic documentation
- **Streamlit**: Frontend web application framework
- **Uvicorn**: ASGI server for FastAPI backend
- **Requests**: HTTP client for frontend-backend communication

### Deployment Configuration
- **Fal Platform**: Cloud deployment configuration with auto-scaling
- **Multi-port Setup**: Frontend (5000) and backend (8000) services
- **Resource Allocation**: CPU, memory, and disk specifications for cloud deployment
- **Environment Variables**: API keys and service configuration management