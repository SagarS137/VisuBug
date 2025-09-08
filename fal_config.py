"""
Fal deployment configuration for VisuBug
"""

import os
from pathlib import Path

# Fal deployment settings
FAL_CONFIG = {
    "name": "visubug-qa-assistant",
    "description": "AI-powered Visual QA Assistant with Streamlit and FastAPI",
    "runtime": "python3.11",
    "requirements": [
        "streamlit>=1.28.0",
        "fastapi>=0.104.0", 
        "uvicorn>=0.24.0",
        "opencv-python>=4.8.0",
        "pillow>=10.0.0",
        "numpy>=1.24.0",
        "requests>=2.31.0",
        "google-genai>=0.8.0",
        "python-multipart>=0.0.6",
        "aiofiles>=23.0.0",
    ],
    "build_command": "pip install -r requirements.txt",
    "start_command": "python backend.py & streamlit run app.py --server.port 5000",
    "ports": {
        "frontend": 5000,
        "backend": 8000
    },
    "environment_variables": {
        "GEMINI_API_KEY": "${GEMINI_API_KEY}",
        "STREAMLIT_SERVER_HEADLESS": "true",
        "STREAMLIT_SERVER_ADDRESS": "0.0.0.0",
        "STREAMLIT_SERVER_PORT": "5000"
    },
    "scaling": {
        "min_instances": 1,
        "max_instances": 10,
        "auto_scale": True
    },
    "resources": {
        "cpu": "1",
        "memory": "2Gi",
        "disk": "10Gi"
    }
}

def get_deployment_config():
    """Get the deployment configuration for Fal"""
    return FAL_CONFIG

def validate_environment():
    """Validate that required environment variables are set"""
    required_vars = ["GEMINI_API_KEY"]
    missing_vars = []
    
    for var in required_vars:
        if not os.getenv(var):
            missing_vars.append(var)
    
    if missing_vars:
        print(f"Warning: Missing environment variables: {', '.join(missing_vars)}")
        print("The application will run with fallback functionality only.")
    
    return len(missing_vars) == 0

def setup_deployment_files():
    """Create necessary deployment files"""
    
    # Create requirements.txt from pyproject.toml dependencies
    requirements_content = """streamlit>=1.28.0
fastapi>=0.104.0
uvicorn>=0.24.0
opencv-python>=4.8.0
pillow>=10.0.0
numpy>=1.24.0
requests>=2.31.0
google-genai>=0.8.0
python-multipart>=0.0.6
aiofiles>=23.0.0
"""
    
    with open("requirements.txt", "w") as f:
        f.write(requirements_content)
    
    # Create Dockerfile for containerized deployment if needed
    dockerfile_content = """FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    libglib2.0-0 \\
    libsm6 \\
    libxext6 \\
    libxrender-dev \\
    libgomp1 \\
    libglib2.0-0 \\
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Expose ports
EXPOSE 5000 8000

# Start both services
CMD ["sh", "-c", "python backend.py & streamlit run app.py --server.port 5000"]
"""
    
    with open("Dockerfile", "w") as f:
        f.write(dockerfile_content)
    
    print("Deployment files created successfully:")
    print("- requirements.txt")
    print("- Dockerfile")

if __name__ == "__main__":
    print("VisuBug Fal Deployment Configuration")
    print("=" * 40)
    
    # Validate environment
    env_valid = validate_environment()
    
    # Setup deployment files
    setup_deployment_files()
    
    # Print configuration summary
    config = get_deployment_config()
    print(f"\nDeployment Name: {config['name']}")
    print(f"Description: {config['description']}")
    print(f"Runtime: {config['runtime']}")
    print(f"Frontend Port: {config['ports']['frontend']}")
    print(f"Backend Port: {config['ports']['backend']}")
    
    if env_valid:
        print("\n✅ Environment configuration is valid")
    else:
        print("\n⚠️  Some environment variables are missing")
    
    print("\nReady for Fal deployment!")
