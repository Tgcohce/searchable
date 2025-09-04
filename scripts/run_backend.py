"""Script to run the FastAPI backend server."""

import sys
import os
from pathlib import Path
import uvicorn

# Add project root to Python path so backend module can be imported
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

def main():
    """Run the FastAPI backend server."""
    print("🚀 Starting Document Search Backend Server...")
    print("📍 Server will be available at: http://localhost:8000")
    print("📖 API documentation at: http://localhost:8000/docs")
    print("⏹️  Press Ctrl+C to stop the server")
    print("-" * 50)
    
    try:
        uvicorn.run(
            "backend.main:app",
            host="0.0.0.0",
            port=8000,
            reload=True,
            log_level="info"
        )
    except KeyboardInterrupt:
        print("\n👋 Server stopped")

if __name__ == "__main__":
    main()
