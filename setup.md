# Setup & Deployment Guide

This document outlines the steps to run the Oral Cancer Screening Tool locally on your machine and how to deploy it to Hugging Face Spaces.

## 1. Local Setup

### Prerequisites
- Python 3.10 or higher installed on your system.

### Installation Steps

1. **Navigate to the project directory**
   Open your terminal or command prompt and navigate to the project folder:
   ```bash
   cd path/to/ORAL_CANCER_PHASE_1
   ```

2. **Create a Virtual Environment (Recommended)**
   It is best practice to use a virtual environment to manage dependencies:
   ```bash
   # Create a virtual environment named 'venv'
   python -m venv venv
   
   # Activate the virtual environment
   # On macOS/Linux:
   source venv/bin/activate
   # On Windows:
   venv\Scripts\activate
   ```

3. **Install Dependencies**
   Install the required Python packages using `pip`:
   ```bash
   pip install -r requirements.txt
   ```

4. **Ensure Model Weights are Present**
   Make sure the `model.pth` file is located in the root of the project directory (alongside `app.py`). Without this file, the app will run with untrained weights and provide random predictions.

5. **Run the Application**
   Start the Gradio server:
   ```bash
   python app.py
   ```

6. **Access the Web UI**
   Once the server starts, it will display a local URL in the terminal (usually `http://127.0.0.1:7860`). Open this link in your web browser to use the tool.

---

## 2. Deployment to Hugging Face Spaces

This project is structured specifically to be easily deployed as a Hugging Face Space using the Gradio SDK.

### Deployment Steps

1. **Create a Hugging Face Account**
   If you don't have one, sign up at [huggingface.co](https://huggingface.co/).

2. **Create a New Space**
   - Go to your profile and click on **New Space** (or visit [huggingface.co/new-space](https://huggingface.co/new-space)).
   - Provide a **Space name** (e.g., `oral-cancer-screening`).
   - Select a **License** (e.g., MIT, Apache 2.0).
   - For **Select the Space SDK**, choose **Gradio**.
   - Choose the Space hardware (the free `CPU basic` tier is sufficient since the code is optimized for CPU inference).
   - Click **Create Space**.

3. **Upload Project Files**
   Upload the following files and folders from your local project into the root of the new Hugging Face Space repository:
   - `app.py`
   - `requirements.txt`
   - `model.pth` (Ensure this finishes uploading as it is a large file)
   - `sample/` (Upload the folder containing the sample images)

   *You can upload files directly through the Hugging Face web interface by clicking "Add file" -> "Upload files", or by cloning the Space repository via Git and pushing the files.*

4. **Build and Launch**
   Once the files are committed to the Space, Hugging Face will automatically detect the `requirements.txt` and `app.py` files, install the dependencies, and build the environment. 
   
   Wait a few minutes for the status to change from "Building" to "Running". Your application is now live and publicly accessible!
