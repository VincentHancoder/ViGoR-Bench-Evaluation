#!/usr/bin/env python3
"""
Video evaluation runner for ViGoR-Bench.

Evaluates video outputs from video-generation models. Supports two modes:
1. Full video mode (default): encodes the video as base64 inline data.
2. Frame extraction mode: extracts keyframes and evaluates as an image sequence.

Each sample is scored on four dimensions: Background Consistency, Rule Obey,
Beneficial Action, and Visual Quality (each scored 0-100).

Usage:
    # Full video mode (default)
    python run_video_eval.py \
        --task maze_navigation \
        --model kling-v1-6 \
        --benchmark-dir ./data/maze_navigation \
        --output-dir ./data/model_outputs/kling-v1-6/maze_navigation

    # Frame extraction mode
    python run_video_eval.py \
        --task maze_navigation \
        --model kling-v1-6 \
        --benchmark-dir ./data/maze_navigation \
        --output-dir ./data/model_outputs/kling-v1-6/maze_navigation \
        --use-frame-extraction --num-frames 6
"""

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from gemini_client import GeminiClient
from evaluator import KeyframeEvaluator
from eval_config import get_templates


def extract_frames_from_video(
    video_path: str, num_frames: int = 8, method: str = "uniform"
) -> list:
    """
    Extract keyframes from a video file.

    Args:
        video_path: Path to the video file.
        num_frames: Number of middle frames to extract (total = num_frames + 2
                    including first and last frame).
        method: Extraction method — "uniform" for evenly spaced frames.

    Returns:
        List of PIL.Image objects.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []

    if method == "uniform":
        if num_frames <= 0:
            frame_indices = [0, total_frames - 1]
        else:
            frame_indices = [0]
            if total_frames > 2:
                step = (total_frames - 1) / (num_frames + 1)
                for i in range(1, num_frames + 1):
                    frame_indices.append(int(i * step))
            frame_indices.append(total_frames - 1)

        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(frame_rgb))

    cap.release()

    if not frames:
        raise ValueError(f"Could not extract frames from: {video_path}")

    return frames


def run_video_evaluation(
    api_key: str,
    model_input_json: str,
    model_output_json: str,
    output_json: str = None,
    task_name: str = None,
    model_name: str = None,
    base_dir: str = "test_data",
    gen_dir: str = "gen_videos",
    prompt_template: str = None,
    use_frame_extraction: bool = False,
    num_middle_frames: int = 6,
    extract_all_frames: bool = False,
    max_frames: int = 16,
    video_extension: str = ".mp4",
    gemini_model: str = "gemini-2.5-pro",
):
    """
    Run video evaluation on model outputs.

    Args:
        api_key: Gemini API key.
        model_input_json: Path to benchmark records.json.
        model_output_json: Path to model's generated_records.json.
        output_json: Path to save evaluation results.
        task_name: Task name for labeling.
        model_name: Model name for labeling.
        base_dir: Base directory for benchmark data.
        gen_dir: Directory containing generated videos.
        prompt_template: The CoT evaluation prompt template.
        use_frame_extraction: If True, extract frames instead of sending full video.
        num_middle_frames: Number of middle frames to extract.
        extract_all_frames: Extract all frames (up to max_frames).
        max_frames: Maximum frames when extracting all.
        video_extension: Video file extension.
        gemini_model: Gemini model name for evaluation.
    """
    if output_json is None:
        if task_name and model_name:
            output_json = f"{task_name}_{model_name}_video.json"
        else:
            output_json = "video_evaluation_results.json"

    try:
        client = GeminiClient(api_key=api_key, model=gemini_model)
        evaluator = KeyframeEvaluator(client)
        if use_frame_extraction:
            print("[INFO] Using frame extraction mode")
        else:
            print("[INFO] Using full video mode (base64 inline)")
    except Exception as e:
        print(f"[ERROR] Initialization failed: {e}")
        return

    # Load data
    try:
        with open(model_input_json, "r", encoding="utf-8") as f:
            model_inputs = json.load(f)
        try:
            with open(model_output_json, "r", encoding="utf-8") as f:
                samples = json.load(f)
        except FileNotFoundError:
            print(f"[WARN] Model output not found: {model_output_json}")
            samples = []
    except Exception as e:
        print(f"[ERROR] Failed to load data: {e}")
        return

    all_expected_ids = {s.get("id") for s in model_inputs if s.get("id")}
    generated_ids = {s.get("id") for s in samples if s.get("id")}
    missing_ids = all_expected_ids - generated_ids

    if missing_ids:
        print(f"[WARN] {len(missing_ids)} missing samples will be recorded as 0.")

    # Resume
    all_results = []
    processed_ids = set()

    if os.path.exists(output_json):
        try:
            with open(output_json, "r", encoding="utf-8") as f:
                existing = json.load(f)
                all_results = existing.get("samples", [])
                processed_ids = {
                    s.get("id")
                    for s in all_results
                    if s.get("id") is not None
                    and len(s.get("frames", [])) > 0
                    and s["frames"][0].get("status") != "error"
                }
                processed_ids.discard(None)
                print(f"[INFO] Resumed {len(processed_ids)} successful samples.")
        except Exception:
            all_results = []

    remaining = [s for s in samples if s.get("id") not in processed_ids]
    print(f"[INFO] Evaluating {len(remaining)} new samples...")

    for sample_idx, sample in enumerate(
        tqdm(remaining, desc="Video evaluation"), len(all_results) + 1
    ):
        sample_id = sample.get("id")
        if not sample_id:
            continue

        try:
            model_input = next(
                (mi for mi in model_inputs if mi.get("id") == sample_id), None
            )
            if model_input is None:
                continue

            instruction = model_input.get("edit_instruction", "").strip()
            ref_text = model_input.get("ref_text", "").strip()
            first_frame_path = os.path.join(
                base_dir, model_input.get("input_image", "").strip()
            )

            output_image = model_input.get("output_image", "").strip()
            ref_image_path = (
                os.path.join(base_dir, output_image) if output_image else None
            )

            generated_video = sample.get(
                "generated_video", sample.get("generated_image", "")
            )
            if not generated_video:
                continue
            video_path = os.path.join(gen_dir, generated_video.strip())

            sample_result = {
                "id": sample_id,
                "sample_index": sample_idx,
                "instruction": instruction,
                "input_image": first_frame_path,
                "gen_video": video_path,
                "ref_text": ref_text,
                "ref_image": ref_image_path,
                "has_instruction": bool(instruction),
                "frames": [],
            }

            # Load input frame
            if not os.path.exists(first_frame_path):
                raise FileNotFoundError(f"Input not found: {first_frame_path}")
            if not os.path.exists(video_path):
                raise FileNotFoundError(f"Video not found: {video_path}")

            first_frame = Image.open(first_frame_path)

            # Prepare video input
            if use_frame_extraction:
                try:
                    if extract_all_frames:
                        cap = cv2.VideoCapture(video_path)
                        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        cap.release()
                        n = min(total - 2, max_frames - 2) if total > max_frames else total - 2
                        extracted = extract_frames_from_video(video_path, num_frames=max(0, n))
                    else:
                        extracted = extract_frames_from_video(
                            video_path, num_frames=num_middle_frames
                        )
                    video_input = extracted
                    sample_result["use_frame_extraction"] = True
                    sample_result["num_extracted_frames"] = len(extracted)
                except Exception as e:
                    print(f"\n[ERROR] Frame extraction failed for sample {sample_idx}: {e}")
                    sample_result["status"] = "error"
                    sample_result["message"] = str(e)
                    all_results.append(sample_result)
                    continue
            else:
                # Full video mode — pass video file path to evaluator
                video_input = video_path
                sample_result["use_frame_extraction"] = False

            # Load reference image
            ref_image = None
            if ref_image_path and os.path.isfile(ref_image_path):
                try:
                    ref_image = Image.open(ref_image_path)
                except Exception:
                    ref_image = None

            # Evaluate with retry and fallback
            MAX_RETRIES = 10
            result = None

            for retry in range(MAX_RETRIES):
                try:
                    result = evaluator.evaluate_frame_cot_with_ref(
                        first_frame=first_frame,
                        target_frame=video_input,
                        ref_image=ref_image,
                        instruction=instruction,
                        first_frame_description="See input image",
                        expected_motion=ref_text,
                        frame_index=1,
                        prompt_template=prompt_template,
                        verbose=False,
                    )

                    # Auto-fallback: if full video was rejected, try frame extraction
                    if (
                        not use_frame_extraction
                        and result.get("status") != "success"
                    ):
                        msg = (result.get("message") or "").lower()
                        fallback_keywords = [
                            "fileuri", "invalid_argument", "unsupported",
                            "not support video", "file not found",
                        ]
                        if any(k in msg for k in fallback_keywords):
                            print(f"  [FALLBACK] Switching to frame extraction for sample {sample_idx}")
                            try:
                                extracted = extract_frames_from_video(
                                    video_path, num_frames=num_middle_frames
                                )
                                video_input = extracted
                                sample_result["use_frame_extraction"] = True
                                sample_result["num_extracted_frames"] = len(extracted)
                                result = evaluator.evaluate_frame_cot_with_ref(
                                    first_frame=first_frame,
                                    target_frame=video_input,
                                    ref_image=ref_image,
                                    instruction=instruction,
                                    first_frame_description="See input image",
                                    expected_motion=ref_text,
                                    frame_index=1,
                                    prompt_template=prompt_template,
                                    verbose=False,
                                )
                            except Exception as fb_e:
                                result = {"status": "error", "message": str(fb_e)}

                    if result.get("status") == "success":
                        score_info = (
                            f"  BG={result.get('Background_Consistency', 'N/A')} | "
                            f"Rule={result.get('Rule_Obey', 'N/A')} | "
                            f"Beneficial={result.get('Beneficial_Action', 'N/A')} | "
                            f"VQ={result.get('Visual_Quality', 'N/A')}"
                        )
                        print(score_info)
                        break
                    else:
                        if retry < MAX_RETRIES - 1:
                            time.sleep(2)

                except Exception as e:
                    # Try fallback on exception too
                    if not use_frame_extraction and isinstance(video_input, str):
                        try:
                            extracted = extract_frames_from_video(
                                video_path, num_frames=num_middle_frames
                            )
                            video_input = extracted
                            sample_result["use_frame_extraction"] = True
                            result = evaluator.evaluate_frame_cot_with_ref(
                                first_frame=first_frame,
                                target_frame=video_input,
                                ref_image=ref_image,
                                instruction=instruction,
                                first_frame_description="See input image",
                                expected_motion=ref_text,
                                frame_index=1,
                                prompt_template=prompt_template,
                                verbose=False,
                            )
                            if result.get("status") == "success":
                                break
                        except Exception:
                            pass

                    result = {"status": "error", "message": str(e)}
                    if retry < MAX_RETRIES - 1:
                        time.sleep(2)

            if result is None:
                result = {"status": "error", "message": "All retries exhausted"}

            sample_result["frames"].append(result)

            # Compute scores
            success_frames = [
                f for f in sample_result["frames"] if f.get("status") == "success"
            ]
            if success_frames:
                bg = [f.get("Background_Consistency", 0) for f in success_frames]
                rule = [f.get("Rule_Obey", 0) for f in success_frames]
                beneficial = [f.get("Beneficial_Action", 0) for f in success_frames]
                vq = [f.get("Visual_Quality", 0) for f in success_frames]

                sample_result["average_background_consistency"] = sum(bg) / len(bg)
                sample_result["average_rule_obey"] = sum(rule) / len(rule)
                sample_result["average_beneficial_action"] = sum(beneficial) / len(beneficial)
                sample_result["average_visual_quality"] = sum(vq) / len(vq)
                sample_result["average_score"] = (
                    sample_result["average_background_consistency"]
                    + sample_result["average_rule_obey"]
                    + sample_result["average_beneficial_action"]
                    + sample_result["average_visual_quality"]
                ) / 4
                sample_result["status"] = "success"
            else:
                sample_result["average_score"] = 0
                sample_result["status"] = "error"

            # Update or append
            existing_idx = next(
                (i for i, r in enumerate(all_results) if r.get("id") == sample_id),
                None,
            )
            if existing_idx is not None:
                all_results[existing_idx] = sample_result
            else:
                all_results.append(sample_result)

        except Exception as e:
            print(f"\n[ERROR] Sample {sample_idx}: {e}")
            continue
        finally:
            time.sleep(1)

    # Missing samples
    for mid in missing_ids:
        mi = next((m for m in model_inputs if m.get("id") == mid), None)
        if mi:
            all_results.append({
                "id": mid,
                "sample_index": len(all_results) + 1,
                "instruction": mi.get("edit_instruction", "").strip(),
                "gen_video": "MISSING",
                "status": "missing",
                "frames": [{
                    "status": "missing",
                    "Background_Consistency": 0,
                    "Rule_Obey": 0,
                    "Beneficial_Action": 0,
                    "Visual_Quality": 0,
                }],
                "average_background_consistency": 0,
                "average_rule_obey": 0,
                "average_beneficial_action": 0,
                "average_visual_quality": 0,
                "average_score": 0,
            })

    # Aggregate
    bg_all, rule_all, ben_all, vq_all = [], [], [], []
    failed_list, missing_list = [], []

    for s in all_results:
        is_missing = s.get("status") == "missing"
        has_success = False
        for frame in s.get("frames", []):
            if "Background_Consistency" in frame:
                bg_all.append(frame["Background_Consistency"])
                rule_all.append(frame["Rule_Obey"])
                ben_all.append(frame.get("Beneficial_Action", 0))
                vq_all.append(frame.get("Visual_Quality", 0))
                if frame.get("status") == "success":
                    has_success = True
        if is_missing:
            missing_list.append({"id": s.get("id")})
        elif not has_success and s.get("frames"):
            failed_list.append({"id": s.get("id")})

    total_expected = len(all_expected_ids)

    final_result = {
        "task_name": task_name,
        "model_name": model_name,
        "evaluation_type": "video",
        "total_expected_samples": total_expected,
        "generated_samples": len(generated_ids),
        "missing_samples_count": len(missing_list),
        "failed_samples_count": len(failed_list),
        "success_samples": total_expected - len(missing_list) - len(failed_list),
        "use_frame_extraction": use_frame_extraction,
        "statistics": {
            "average_background_consistency": sum(bg_all) / total_expected if total_expected else 0,
            "average_rule_obey": sum(rule_all) / total_expected if total_expected else 0,
            "average_beneficial_action": sum(ben_all) / total_expected if total_expected else 0,
            "average_visual_quality": sum(vq_all) / total_expected if total_expected else 0,
        },
        "samples": all_results,
    }

    os.makedirs(os.path.dirname(output_json) if os.path.dirname(output_json) else ".", exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(final_result, f, ensure_ascii=False, indent=2)

    stats = final_result["statistics"]
    print(f"\n{'=' * 60}")
    print(f"Video Evaluation Complete")
    print(f"{'=' * 60}")
    print(f"Task: {task_name}  |  Model: {model_name}")
    print(f"Mode: {'frame extraction' if use_frame_extraction else 'full video (base64 inline)'}")
    print(f"Expected: {total_expected}  |  Success: {final_result['success_samples']}")
    print(f"\nMetrics:")
    print(f"  Background Consistency : {stats['average_background_consistency']:.4f}")
    print(f"  Rule Obey              : {stats['average_rule_obey']:.4f}")
    print(f"  Beneficial Action      : {stats['average_beneficial_action']:.4f}")
    print(f"  Visual Quality         : {stats['average_visual_quality']:.4f}")
    print(f"\nResults saved to: {output_json}")
    print(f"{'=' * 60}")


def main():
    parser = argparse.ArgumentParser(
        description="ViGoR-Bench Video Evaluation Runner"
    )
    parser.add_argument("--task", required=True, help="Task or subcategory name")
    parser.add_argument("--model", required=True, help="Model name")
    parser.add_argument("--benchmark-dir", required=True,
                        help="Benchmark data directory")
    parser.add_argument("--output-dir", required=True,
                        help="Model output directory")
    parser.add_argument("--results-dir", default="./results",
                        help="Directory to save evaluation results")
    parser.add_argument("--api-key", default=None,
                        help="Gemini API key (or set GEMINI_API_KEY env var)")
    parser.add_argument("--gemini-model", default="gemini-2.5-pro",
                        help="Gemini model for evaluation")
    parser.add_argument("--use-frame-extraction", action="store_true",
                        help="Extract frames instead of sending full video")
    parser.add_argument("--num-frames", type=int, default=6,
                        help="Number of middle frames to extract (default: 6)")
    parser.add_argument("--extract-all-frames", action="store_true",
                        help="Extract all frames (up to --max-frames)")
    parser.add_argument("--max-frames", type=int, default=16,
                        help="Max frames when extracting all (default: 16)")
    parser.add_argument("--video-ext", default=".mp4",
                        help="Video file extension (default: .mp4)")
    parser.add_argument("--output-json", default=None,
                        help="Custom output JSON path")
    args = parser.parse_args()

    templates = get_templates(args.task)
    prompt_template = templates["cot"]

    input_json = os.path.join(args.benchmark_dir, "records.json")
    output_json_path = os.path.join(args.output_dir, "generated_records.json")
    result_path = args.output_json or os.path.join(
        args.results_dir, args.model, f"{args.task}_video.json"
    )

    print(f"{'=' * 70}")
    print(f"ViGoR-Bench Video Evaluation")
    print(f"{'=' * 70}")
    print(f"Task: {args.task}  |  Model: {args.model}")
    print(f"Mode: {'frame extraction' if args.use_frame_extraction else 'full video'}")
    print(f"{'=' * 70}\n")

    run_video_evaluation(
        api_key=args.api_key,
        model_input_json=input_json,
        model_output_json=output_json_path,
        output_json=result_path,
        task_name=args.task,
        model_name=args.model,
        base_dir=args.benchmark_dir,
        gen_dir=args.output_dir,
        prompt_template=prompt_template,
        use_frame_extraction=args.use_frame_extraction,
        num_middle_frames=args.num_frames,
        extract_all_frames=args.extract_all_frames,
        max_frames=args.max_frames,
        video_extension=args.video_ext,
        gemini_model=args.gemini_model,
    )


if __name__ == "__main__":
    main()
