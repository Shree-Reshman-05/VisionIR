"""
Utility functions for file handling and ID generation.
"""

import os
import uuid
import aiofiles
from fastapi import UploadFile
from backend.config import settings


def generate_id() -> str:
    """Generates a unique identifier for files and jobs."""
    return str(uuid.uuid4())


async def save_upload_file(upload_file: UploadFile, file_id: str) -> str:
    """Asynchronously saves an uploaded file to disk."""
    extension = os.path.splitext(upload_file.filename)[1]
    file_path = os.path.join(settings.upload_dir, f"{file_id}{extension}")

    async with aiofiles.open(file_path, "wb") as out_file:
        content = await upload_file.read()
        await out_file.write(content)

    return file_path
