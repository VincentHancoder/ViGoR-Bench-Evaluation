"""
GeminiClient - Clean Gemini API client for ViGoR-Bench evaluation.

Uses the standard Google Gemini API (generativelanguage.googleapis.com).
API key can be provided via the GEMINI_API_KEY environment variable or
as a constructor parameter.
"""

import os
import json
import time
import base64
import traceback

import cv2
import numpy as np
import requests
from PIL import Image


GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


class GeminiClient:
    """Client for the Google Gemini API supporting text, image, and video inputs."""

    def __init__(self, api_key: str = None, model: str = "gemini-2.5-pro"):
        """
        Initialize the Gemini API client.

        Args:
            api_key: Google Gemini API key. Falls back to the GEMINI_API_KEY
                     environment variable if not provided.
            model: Default model name to use for API calls.
        """
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Gemini API key is required. Provide it as a parameter or "
                "set the GEMINI_API_KEY environment variable."
            )
        self.model = model

    # ------------------------------------------------------------------
    # Image encoding
    # ------------------------------------------------------------------

    @staticmethod
    def encode_image(image_input, resize: int = 1024) -> str:
        """
        Encode an image to a base64 JPEG string, optionally resizing it.

        Args:
            image_input: A file path (str) or a PIL.Image.Image object.
            resize: Maximum dimension (height or width). Set to None to skip.

        Returns:
            Base64-encoded JPEG string.
        """
        if isinstance(image_input, str):
            raw_img = cv2.imread(image_input)
            if raw_img is None:
                raise FileNotFoundError(f"Cannot read image: {image_input}")
        elif isinstance(image_input, Image.Image):
            raw_img = cv2.cvtColor(np.array(image_input), cv2.COLOR_RGB2BGR)
        else:
            raise ValueError("image_input must be a file path or PIL.Image object")

        h, w, _ = raw_img.shape
        if resize is not None and isinstance(resize, int):
            ratio = resize / max(h, w)
            if ratio < 1.0:
                new_h, new_w = int(h * ratio), int(w * ratio)
                raw_img = cv2.resize(raw_img, (new_w, new_h))

        img_bin = cv2.imencode(".jpg", raw_img)[1].tobytes()
        return base64.b64encode(img_bin).decode("utf-8")

    @staticmethod
    def encode_video(video_path: str) -> str:
        """
        Encode a video file to a base64 string.

        Args:
            video_path: Path to the video file.

        Returns:
            Base64-encoded string of the video bytes.
        """
        with open(video_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    # ------------------------------------------------------------------
    # API call
    # ------------------------------------------------------------------

    def call_api(self, request_data: dict, max_retries: int = 10,
                 verbose: bool = False, model: str = None) -> str | None:
        """
        Send a request to the Gemini API with retry logic.

        Args:
            request_data: The JSON request body (Google AI format).
            max_retries: Maximum number of retry attempts.
            verbose: Whether to print raw responses.
            model: Model name override.

        Returns:
            The text response string, or None on failure.
        """
        model = model or self.model
        url = f"{GEMINI_API_BASE}/{model}:generateContent?key={self.api_key}"
        headers = {"Content-Type": "application/json"}

        for attempt in range(1, max_retries + 1):
            response = None
            try:
                response = requests.post(
                    url, headers=headers, data=json.dumps(request_data),
                    timeout=300,
                )
                response_json = response.json()
                if verbose:
                    print(response_json)

                # Extract text from candidates
                answer = self._extract_text(response_json)
                return answer

            except Exception as e:
                print(f"API call failed: {e}, attempt {attempt}/{max_retries}")
                if response is not None:
                    try:
                        print(response.text[:500])
                    except Exception:
                        pass
                if attempt < max_retries:
                    time.sleep(5)

        return None

    @staticmethod
    def _extract_text(response_json: dict) -> str:
        """Extract text content from a Gemini API response."""
        candidates = response_json.get("candidates", [])
        if not candidates:
            error_msg = response_json.get("error", {}).get("message", "Unknown error")
            raise ValueError(f"No candidates in response: {error_msg}")

        parts = candidates[0].get("content", {}).get("parts", [])
        texts = []
        for part in parts:
            if "text" in part and not part.get("thought"):
                texts.append(part["text"])

        answer = "".join(texts)

        # Strip markdown code block wrappers if present
        if answer.startswith("```") and answer.endswith("```"):
            lines = answer.split("\n")
            if lines[0].strip().startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            answer = "\n".join(lines)

        return answer

    # ------------------------------------------------------------------
    # High-level evaluate method
    # ------------------------------------------------------------------

    def evaluate(self, prompt: str, image_list: list,
                 model: str = None, verbose: bool = False) -> tuple:
        """
        Send a multimodal evaluation request with text + images/video.

        Each element in image_list can be:
        - A PIL.Image.Image object (encoded as inline JPEG)
        - A file path to an image (encoded as inline JPEG)
        - A file path to a video (encoded as inline video/mp4)

        Args:
            prompt: The text prompt.
            image_list: List of images/videos to include.
            model: Model override.
            verbose: Print debug info.

        Returns:
            A tuple of (status, response_text) where status is
            "success" or "fail".
        """
        parts = [{"text": prompt}]

        for item in image_list:
            if isinstance(item, str):
                # File path - determine if image or video
                is_video = any(
                    item.lower().endswith(ext)
                    for ext in [".mp4", ".avi", ".mov", ".mkv", ".webm"]
                )
                if is_video:
                    video_data = self.encode_video(item)
                    parts.append({
                        "inlineData": {
                            "mimeType": "video/mp4",
                            "data": video_data,
                        }
                    })
                else:
                    b64_data = self.encode_image(item)
                    parts.append({
                        "inlineData": {
                            "mimeType": "image/jpeg",
                            "data": b64_data,
                        }
                    })
            elif isinstance(item, Image.Image):
                b64_data = self.encode_image(item)
                parts.append({
                    "inlineData": {
                        "mimeType": "image/jpeg",
                        "data": b64_data,
                    }
                })
            else:
                raise ValueError(f"Unsupported input type: {type(item)}")

        request_data = {
            "contents": [{
                "role": "user",
                "parts": parts,
            }],
            "generationConfig": {
                "temperature": 0.9,
                "topP": 0.95,
                "maxOutputTokens": 4096,
            },
        }

        response = self.call_api(request_data, model=model, verbose=verbose)
        status = "success" if response is not None else "fail"
        return status, response


if __name__ == "__main__":
    # Quick smoke test
    client = GeminiClient()
    print(f"GeminiClient initialized with model: {client.model}")
    print("Set GEMINI_API_KEY environment variable before running evaluations.")
