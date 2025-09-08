import streamlit as st
import requests
import base64
import json
import io
from PIL import Image
import time

# Set page config
st.set_page_config(
    page_title="VisuBug - AI Visual QA Assistant",
    page_icon="🐛",
    layout="wide"
)

# Initialize session state
if 'selected_module' not in st.session_state:
    st.session_state.selected_module = None
if 'processing' not in st.session_state:
    st.session_state.processing = False

def reset_module_selection():
    """Reset module selection and clear uploads"""
    st.session_state.selected_module = None
    st.session_state.processing = False

def call_backend_api(endpoint, files, data=None):
    """Call FastAPI backend endpoint"""
    try:
        backend_url = "http://localhost:8000"
        response = requests.post(f"{backend_url}/{endpoint}", files=files, data=data)
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API Error: {response.status_code} - {response.text}")
            return None
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to backend service. Please ensure the FastAPI server is running on port 8000.")
        return None
    except Exception as e:
        st.error(f"API Error: {str(e)}")
        return None

def display_results(result_data, module_type):
    """Display results based on module type"""
    if not result_data:
        return
        
    st.subheader("Results")
    
    # Display processed image
    if 'annotated_image' in result_data:
        try:
            image_data = base64.b64decode(result_data['annotated_image'])
            image = Image.open(io.BytesIO(image_data))
            st.image(image, caption="Annotated Result", use_column_width=True)
            
            # Download button for annotated image
            st.download_button(
                label="Download Annotated Image",
                data=image_data,
                file_name=f"{module_type}_annotated.png",
                mime="image/png"
            )
        except Exception as e:
            st.error(f"Error displaying image: {str(e)}")
    
    # Display analysis results
    if 'analysis' in result_data:
        st.subheader("Analysis")
        if isinstance(result_data['analysis'], dict):
            st.json(result_data['analysis'])
        else:
            st.text(result_data['analysis'])
    
    # Display summary
    if 'summary' in result_data:
        st.subheader("Summary")
        st.text(result_data['summary'])
    
    # Download JSON report
    if 'report' in result_data:
        json_data = json.dumps(result_data['report'], indent=2)
        st.download_button(
            label="Download JSON Report",
            data=json_data,
            file_name=f"{module_type}_report.json",
            mime="application/json"
        )

# Main UI
st.title("🐛 VisuBug - AI Visual QA Assistant")

# How to use section
st.header("How to Use")
st.info("""
• **Visual Regression**: Upload before/after screenshots to detect visual differences and misalignments
• **Accessibility Audit**: Upload a screenshot to analyze contrast ratios and identify accessibility issues  
• **BugSnap**: Upload a buggy screenshot to automatically detect overlaps, cropped text, and alignment problems
""")

# Module selection buttons
st.header("Select Module")
col1, col2, col3 = st.columns(3)

with col1:
    if st.button("🔍 Visual Regression", use_container_width=True, type="primary" if st.session_state.selected_module == "regression" else "secondary"):
        st.session_state.selected_module = "regression"

with col2:
    if st.button("♿ Accessibility Audit", use_container_width=True, type="primary" if st.session_state.selected_module == "accessibility" else "secondary"):
        st.session_state.selected_module = "accessibility"

with col3:
    if st.button("🐞 BugSnap", use_container_width=True, type="primary" if st.session_state.selected_module == "bugsnap" else "secondary"):
        st.session_state.selected_module = "bugsnap"

# Module-specific UI
if st.session_state.selected_module:
    st.header(f"{st.session_state.selected_module.title()} Module")
    
    # Back button
    if st.button("← Back to Module Selection"):
        reset_module_selection()
        st.rerun()
    
    # Visual Regression Module
    if st.session_state.selected_module == "regression":
        st.subheader("Upload Before and After Screenshots")
        
        col1, col2 = st.columns(2)
        with col1:
            before_file = st.file_uploader("Before Screenshot", type=['png', 'jpg', 'jpeg'], key="before")
        with col2:
            after_file = st.file_uploader("After Screenshot", type=['png', 'jpg', 'jpeg'], key="after")
        
        if before_file and after_file and not st.session_state.processing:
            if st.button("🔍 Run Visual Regression Analysis", type="primary"):
                st.session_state.processing = True
                with st.spinner("Analyzing visual differences..."):
                    files = {
                        'before': before_file.getvalue(),
                        'after': after_file.getvalue()
                    }
                    result = call_backend_api("regression", files)
                    if result:
                        display_results(result, "regression")
                st.session_state.processing = False
    
    # Accessibility Module
    elif st.session_state.selected_module == "accessibility":
        st.subheader("Upload Screenshot for Accessibility Analysis")
        
        uploaded_file = st.file_uploader("Screenshot", type=['png', 'jpg', 'jpeg'], key="accessibility_upload")
        
        if uploaded_file and not st.session_state.processing:
            if st.button("♿ Run Accessibility Audit", type="primary"):
                st.session_state.processing = True
                with st.spinner("Analyzing accessibility issues..."):
                    files = {'image': uploaded_file.getvalue()}
                    result = call_backend_api("accessibility", files)
                    if result:
                        display_results(result, "accessibility")
                st.session_state.processing = False
    
    # BugSnap Module
    elif st.session_state.selected_module == "bugsnap":
        st.subheader("Upload Screenshot for Bug Detection")
        
        uploaded_file = st.file_uploader("Buggy Screenshot", type=['png', 'jpg', 'jpeg'], key="bugsnap_upload")
        
        if uploaded_file and not st.session_state.processing:
            if st.button("🐞 Run BugSnap Analysis", type="primary"):
                st.session_state.processing = True
                with st.spinner("Detecting bugs and issues..."):
                    files = {'image': uploaded_file.getvalue()}
                    result = call_backend_api("bugsnap", files)
                    if result:
                        display_results(result, "bugsnap")
                st.session_state.processing = False

else:
    st.info("👆 Select a module above to get started with visual QA analysis")

# Footer
st.markdown("---")
st.markdown("**VisuBug** - Powered by Gemini AI and OpenCV")
