"""
Uvicorn Entry Point for the VisionIR Backend.
"""

import uvicorn
from backend.config import settings

if __name__ == "__main__":
    uvicorn.run(
        "backend.app:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        workers=1,  # Set to 1 due to heavy GPU models loading in memory
    )
