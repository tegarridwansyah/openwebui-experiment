import os
import random
import string
import uvicorn
 
# Set up constants
KEY_FILE = ".webui_secret_key"
PORT = os.getenv("PORT", "8080")
HOST = os.getenv("HOST", "0.0.0.0")
USE_OLLAMA_DOCKER = os.getenv("USE_OLLAMA_DOCKER", "false").lower() == "true"
USE_CUDA_DOCKER = os.getenv("USE_CUDA_DOCKER", "false").lower() == "true"
SPACE_ID = os.getenv("SPACE_ID")
ADMIN_USER_EMAIL = os.getenv("ADMIN_USER_EMAIL")
ADMIN_USER_PASSWORD = os.getenv("ADMIN_USER_PASSWORD")
WEBUI_SECRET_KEY = os.getenv("WEBUI_SECRET_KEY", "")
WEBUI_JWT_SECRET_KEY = os.getenv("WEBUI_JWT_SECRET_KEY", "")
 
# Ensure we are in the correct directory
script_dir = os.path.dirname(os.path.realpath(__file__))
 
# Function to generate a random secret key if not provided
def generate_secret_key(length=12):
    return ''.join(random.choice(string.ascii_letters + string.digits) for _ in range(length))
 
# Load or generate the WEBUI_SECRET_KEY
if not (WEBUI_SECRET_KEY and WEBUI_JWT_SECRET_KEY):
    print("Loading WEBUI_SECRET_KEY from file, not provided as an environment variable.")
    if not os.path.exists(KEY_FILE):
        print("Generating WEBUI_SECRET_KEY")
        WEBUI_SECRET_KEY = generate_secret_key()
        with open(KEY_FILE, "w") as f:
            f.write(WEBUI_SECRET_KEY)
    else:
        with open(KEY_FILE, "r") as f:
            WEBUI_SECRET_KEY = f.read().strip()
 
# Set up Docker or CUDA if required
if USE_OLLAMA_DOCKER:
    print("USE_OLLAMA is set to true, starting ollama serve.")
    os.system("ollama serve")
 
if USE_CUDA_DOCKER:
    print("CUDA is enabled, appending LD_LIBRARY_PATH to include torch/cudnn & cublas libraries.")
    cuda_path = "/usr/local/lib/python3.11/site-packages/torch/lib:/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib"
    os.environ["LD_LIBRARY_PATH"] = f"{os.getenv('LD_LIBRARY_PATH', '')}:{cuda_path}"
 
# HuggingFace Space deployment configuration
def create_admin_user():
    if ADMIN_USER_EMAIL and ADMIN_USER_PASSWORD:
        print("Admin user configured, creating")
        uvicorn.run("open_webui.main:app", host=HOST, port=int(PORT), forwarded_allow_ips="*")
 
# Start the Uvicorn server
def start_uvicorn():
    print("Starting uvicorn server...")
    uvicorn.run("open_webui.main:app", host=HOST, port=int(PORT), forwarded_allow_ips="*")
 
if __name__ == "__main__":
    start_uvicorn()