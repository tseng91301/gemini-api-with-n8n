import os
import base64
import tempfile
from typing import List, Optional

def process_image_urls(content: List[dict]) -> List[str]:
    """
    Processes image URLs from OpenAI message content and saves them to temporary files.
    """
    images = []
    for part in content:
        if part.get("type") == "image_url":
            url = part.get("image_url", {}).get("url", "")
            if url.startswith("data:image"):
                try:
                    # Extract mime type and extension
                    header, encoded = url.split(",", 1)
                    mime_type = header.split(";")[0].split(":")[1]
                    ext = "." + mime_type.split("/")[1]
                    if ext == ".jpeg": ext = ".jpg"
                    
                    image_bytes = base64.b64decode(encoded)
                    
                    # Use tempfile to ensure correct extension
                    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                        tmp.write(image_bytes)
                        images.append(tmp.name)
                except Exception as e:
                    print(f"Error processing image: {e}")
    return images

def cleanup_images(image_paths: List[str]):
    """
    Deletes the temporary image files.
    """
    if not image_paths:
        return
    for img_path in image_paths:
        try:
            os.remove(img_path)
        except:
            pass
