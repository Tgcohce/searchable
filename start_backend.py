"""Simple backend startup script."""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Import and run
from backend.main import app
import uvicorn

if __name__ == "__main__":
    print("🚀 Starting Document Search Backend Server...")
    print("📍 Server will be available at: http://localhost:8001")
    print("📖 API documentation at: http://localhost:8001/docs")
    print("⏹️  Press Ctrl+C to stop the server")
    print("-" * 50)
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8001,  # Use different port to avoid conflicts
        reload=False,  # Disable reload for Windows compatibility
        log_level="info"
    )
