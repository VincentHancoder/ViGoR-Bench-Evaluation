"""
KeyframeEvaluator - Evaluation logic for ViGoR-Bench.

Supports two evaluation modes:
- Binary evaluation: single output image compared against input + ground truth
- CoT/Video evaluation: image sequence or video compared against input + ground truth
"""

import json
from typing import List, Dict, Union
from PIL import Image

from gemini_client import GeminiClient
from prompts import World_Knowledge_Binary_Template


class KeyframeEvaluator:
    """Evaluator for visual generation quality using Gemini as the judge."""

    def __init__(self, api_client: GeminiClient):
        """
        Initialize the evaluator.

        Args:
            api_client: A GeminiClient instance for making API calls.
        """
        self.api_client = api_client

    def evaluate_frame_with_ref(
        self,
        first_frame: Union[str, Image.Image],
        target_frame: Union[str, Image.Image],
        instruction: str,
        ref_image: Union[str, Image.Image] = None,
        first_frame_description: str = "",
        expected_motion: str = "",
        frame_index: int = 1,
        prompt_template: str = World_Knowledge_Binary_Template,
        verbose: bool = False,
    ) -> Dict:
        """
        Binary evaluation: compare a single model output image against
        the input image and an optional ground-truth reference.

        Args:
            first_frame: Input image (path or PIL Image).
            target_frame: Model output image (path or PIL Image).
            instruction: The task instruction text.
            ref_image: Optional ground-truth reference image.
            first_frame_description: Optional description of the input image.
            expected_motion: Ground-truth text description.
            frame_index: Frame index (for logging).
            prompt_template: The prompt template string to use.
            verbose: Whether to print debug information.

        Returns:
            A dict with evaluation results and a "status" field.
        """
        has_gt = ref_image is not None

        # Build image-structure preamble
        if has_gt:
            image_structure_info = (
                "Image Structure Information: The input contains 3 images. "
                "1. Input Image, 2. Model Output Image, 3. Ground Truth Image."
            )
        else:
            image_structure_info = (
                "Image Structure Information: The input contains 2 images. "
                "1. Input Image, 2. Model Output Image. "
                "There is NO Ground Truth image provided."
            )

        prompt = prompt_template.format(
            instruction=instruction,
            gt_prompt=expected_motion if expected_motion else "Follow the instruction naturally.",
        )
        prompt = image_structure_info + "\n" + prompt

        if verbose:
            print(f"\n{'=' * 60}")
            print(f"Evaluation: input -> frame {frame_index} (binary, with ref)")
            print(f"Instruction: {instruction}")
            print(f"{'=' * 60}\n")

        # Build image list
        image_list = [first_frame, target_frame]
        if ref_image is not None:
            image_list.append(ref_image)

        # Call API
        status, response = self.api_client.evaluate(
            prompt=prompt,
            image_list=image_list,
            verbose=verbose,
        )

        if status != "success" or response is None:
            return {
                "status": "error",
                "message": "API call failed",
                "raw_response": response,
            }

        # Parse JSON response
        try:
            result = json.loads(response)
            result["status"] = "success"
            result["frame_index"] = frame_index
            result["evaluation_type"] = "frame_with_ref"
            result["has_ref_image"] = has_gt

            if verbose:
                print("Evaluation complete:")
                print(f"  Background Consistency: {result.get('Background_Consistency', 'N/A')}")
                print(f"  Rule Obey: {result.get('Rule_Obey', 'N/A')}")
                print(f"  Reasoning Accuracy: {result.get('Reasoning_Accuracy', 'N/A')}")
                print(f"  Visual Quality: {result.get('Visual_Quality', 'N/A')}")

            return result

        except json.JSONDecodeError as e:
            if verbose:
                print(f"JSON parse error: {e}")
                print(f"Raw response: {response[:500]}...")

            return {
                "status": "error",
                "message": f"JSON parse error: {str(e)}",
                "raw_response": response,
            }

    def evaluate_frame_cot_with_ref(
        self,
        first_frame: Union[str, Image.Image],
        target_frame: Union[list, str],
        instruction: str,
        ref_image: Union[str, Image.Image] = None,
        first_frame_description: str = "",
        expected_motion: str = "",
        frame_index: int = 1,
        prompt_template: str = "",
        verbose: bool = False,
    ) -> Dict:
        """
        CoT / Video evaluation: compare a sequence of model output frames
        (or a video file) against the input and an optional ground-truth reference.

        Args:
            first_frame: Input image (path or PIL Image).
            target_frame: Either a list of PIL Images / file paths (CoT mode),
                          or a single video file path (video mode).
            instruction: The task instruction text.
            ref_image: Optional ground-truth reference image.
            first_frame_description: Optional description of the input image.
            expected_motion: Ground-truth text description.
            frame_index: Frame index (for logging).
            prompt_template: The prompt template string to use.
            verbose: Whether to print debug information.

        Returns:
            A dict with evaluation results and a "status" field.
        """
        is_video = isinstance(target_frame, str)
        has_gt = ref_image is not None

        # Build image-structure preamble
        if is_video:
            if has_gt:
                image_structure_info = (
                    "Image Structure Information: The input consists of 3 items: "
                    "1. Input Image, 2. Model Output Video, 3. Ground Truth Image. "
                    "Please use the last image as the ground truth reference."
                )
            else:
                image_structure_info = (
                    "Image Structure Information: The input consists of 2 items: "
                    "1. Input Image, 2. Model Output Video. "
                    "There is NO ground truth image provided."
                )
        else:
            if has_gt:
                image_structure_info = (
                    "Image Structure Information: The input sequence contains "
                    "multiple images. The FIRST image is the Input. The LAST "
                    "image is the Ground Truth Reference. All images IN BETWEEN "
                    "are the Model Output frames."
                )
            else:
                image_structure_info = (
                    "Image Structure Information: The input sequence contains "
                    "multiple images. The FIRST image is the Input. All "
                    "SUBSEQUENT images are the Model Output frames. "
                    "There is NO Ground Truth image provided."
                )

        prompt = prompt_template.format(
            instruction=instruction,
            gt_prompt=expected_motion if expected_motion else "Follow the instruction naturally.",
        )
        prompt = image_structure_info + "\n" + prompt

        if verbose:
            print(f"\n{'=' * 60}")
            print(f"Evaluation: input -> frame {frame_index} (CoT/video, with ref)")
            print(f"Instruction: {instruction}")
            print(f"{'=' * 60}\n")

        # Build image / video list
        image_list = [first_frame]

        if isinstance(target_frame, list):
            image_list.extend(target_frame)
        else:
            # Single item (video path or single image)
            image_list.append(target_frame)

        if ref_image is not None:
            image_list.append(ref_image)

        # Call API
        status, response = self.api_client.evaluate(
            prompt=prompt,
            image_list=image_list,
            verbose=verbose,
        )

        if status != "success" or response is None:
            return {
                "status": "error",
                "message": "API call failed",
                "raw_response": response,
            }

        # Parse JSON response
        try:
            result = json.loads(response)
            result["status"] = "success"
            result["frame_index"] = frame_index
            result["evaluation_type"] = "cot_with_ref"
            result["has_ref_image"] = has_gt

            if isinstance(target_frame, list):
                result["num_frames"] = len(target_frame)
                result["input_type"] = "frame_list"
            elif isinstance(target_frame, str):
                result["num_frames"] = 1
                result["input_type"] = "video_file"
            else:
                result["num_frames"] = 1
                result["input_type"] = "single_image"

            if verbose:
                print("Evaluation complete:")
                print(f"  Background Consistency: {result.get('Background_Consistency', 'N/A')}")
                print(f"  Rule Obey: {result.get('Rule_Obey', 'N/A')}")
                print(f"  Beneficial Action: {result.get('Beneficial_Action', 'N/A')}")
                print(f"  Visual Quality: {result.get('Visual_Quality', 'N/A')}")

            return result

        except json.JSONDecodeError as e:
            if verbose:
                print(f"JSON parse error: {e}")
                print(f"Raw response: {response[:500]}...")

            return {
                "status": "error",
                "message": f"JSON parse error: {str(e)}",
                "raw_response": response,
            }
