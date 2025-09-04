"""Script to run the Streamlit frontend application."""

import sys
import os
from pathlib import Path
import subprocess

def main():
    """Run the Streamlit frontend application."""
    print("🎨 Starting Document Search Frontend...")
    print("📍 Frontend will be available at: http://localhost:8501")
    print("⏹️  Press Ctrl+C to stop the application")
    print("-" * 50)
    
    # Change to frontend directory
    frontend_path = Path(__file__).parent.parent / "frontend"
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.port", "8501",
            "--server.address", "0.0.0.0"
        ], cwd=frontend_path)
    except KeyboardInterrupt:
        print("\n👋 Frontend stopped")

if __name__ == "__main__":
    main()
