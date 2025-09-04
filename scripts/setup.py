"""Setup script for initializing the document search system."""

import os
import sys
from pathlib import Path
import subprocess
import sqlite3

def check_python_version():
    """Check if Python version is compatible."""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        return False
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} detected")
    return True

def install_dependencies():
    """Install required Python packages."""
    print("📦 Installing dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False

def check_tesseract():
    """Check if Tesseract OCR is installed."""
    try:
        subprocess.run(["tesseract", "--version"], capture_output=True, check=True)
        print("✅ Tesseract OCR found")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("⚠️  Tesseract OCR not found. OCR features will be limited.")
        print("   Install from: https://github.com/tesseract-ocr/tesseract")
        return False

def setup_directories():
    """Create necessary directories."""
    directories = [
        "data",
        "data/uploads",
        "logs"
    ]
    
    for dir_path in directories:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created directory: {dir_path}")

def initialize_database():
    """Initialize the SQLite database."""
    try:
        # Import and run database initialization
        sys.path.append('backend')
        from backend.database import init_database
        init_database()
        print("✅ Database initialized successfully")
        return True
    except Exception as e:
        print(f"❌ Failed to initialize database: {e}")
        return False

def create_env_file():
    """Create a sample .env file."""
    env_content = """# Document Search System Configuration

# LLM Provider (openai, anthropic, local)
LLM_PROVIDER=openai

# API Keys (uncomment and set as needed)
# OPENAI_API_KEY=your_openai_key_here
# ANTHROPIC_API_KEY=your_anthropic_key_here
# LOCAL_LLM_URL=http://localhost:11434

# Database settings
DATABASE_URL=sqlite:///./data/documents.db
VECTOR_INDEX_PATH=./data/faiss_index

# File upload settings
UPLOAD_DIR=./data/uploads
MAX_FILE_SIZE=52428800

# Embedding settings
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_DIMENSION=384
CHUNK_SIZE=512
CHUNK_OVERLAP=50

# Search settings
MAX_SEARCH_RESULTS=20
SIMILARITY_THRESHOLD=0.7

# OCR settings
OCR_LANGUAGE=eng
OCR_DPI=300

# Logging
LOG_LEVEL=INFO
"""
    
    env_path = Path(".env")
    if not env_path.exists():
        with open(env_path, "w") as f:
            f.write(env_content)
        print("✅ Created .env configuration file")
    else:
        print("✅ .env file already exists")

def main():
    """Main setup function."""
    print("🚀 Setting up Document Search & RAG System")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Setup directories
    setup_directories()
    
    # Create environment file
    create_env_file()
    
    # Install dependencies
    if not install_dependencies():
        return False
    
    # Check optional dependencies
    check_tesseract()
    
    # Initialize database
    if not initialize_database():
        return False
    
    print("\n🎉 Setup completed successfully!")
    print("\nNext steps:")
    print("1. Configure your LLM provider in the .env file")
    print("2. Start the backend: cd backend && python main.py")
    print("3. Start the frontend: cd frontend && streamlit run app.py")
    print("\nFor more information, see README.md")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
