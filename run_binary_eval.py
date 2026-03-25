#!/usr/bin/env python3
"""
Binary evaluation runner for ViGoR-Bench.

Evaluates single-image model outputs against input images and ground truth
using the Gemini API as the judge. Each sample is scored on four dimensions:
Background Consistency, Rule Obey, Reasoning Accuracy, and Visual Quality
(each scored as 0 or 1).

Usage:
    python run_binary_eval.py \
        --task maze_navigation \
        --model flux-kontext \
        --benchmark-dir ./data/maze_navigation \
        --output-dir ./data/model_outputs/flux-kontext/maze_navigation \
        --results-dir ./results
"""

import argparse
import json
import os
import time
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from gemini_client import GeminiClient
from evaluator import KeyframeEvaluator
from eval_config import get_templates


def run_binary_evaluation(
    api_key: str,
    model_input_json: str,
    model_output_json: str,
    output_json: str = None,
    task_name: str = None,
    model_name: str = None,
    base_dir: str = "test_data",
    gen_dir: str = "gen_images",
    prompt_template: str = None,
    gemini_model: str = "gemini-2.5-pro",
):
    """
    Run binary evaluation on model outputs.

    Args:
        api_key: Gemini API key.
        model_input_json: Path to benchmark records.json (ground truth).
        model_output_json: Path to model's generated_records.json.
        output_json: Path to save evaluation results (auto-generated if None).
        task_name: Task name for labeling results.
        model_name: Model name for labeling results.
        base_dir: Base directory for benchmark data (input/reference images).
        gen_dir: Directory containing model-generated images.
        prompt_template: The evaluation prompt template string.
        gemini_model: Gemini model name to use for evaluation.
    """
    # Auto-generate output filename
    if output_json is None:
        if task_name and model_name:
            output_json = f"{task_name}_{model_name}_binary.json"
        else:
            output_json = "binary_evaluation_results.json"

    # Initialize client and evaluator
    try:
        client = GeminiClient(api_key=api_key, model=gemini_model)
        evaluator = KeyframeEvaluator(client)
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
            print(f"[WARN] Model output file not found: {model_output_json}")
            print("       Will record all samples as missing (score = 0).")
            samples = []
    except Exception as e:
        print(f"[ERROR] Failed to load input data: {e}")
        return

    # Track expected vs. generated samples
    all_expected_ids = {s.get("id") for s in model_inputs if s.get("id")}
    generated_ids = {s.get("id") for s in samples if s.get("id")}
    missing_ids = all_expected_ids - generated_ids

    if missing_ids:
        print(f"[WARN] {len(missing_ids)} missing samples will be recorded as 0.")

    # Resume from existing results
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
                    and s.get("frames", [{}])[0].get("status") != "error"
                }
                processed_ids.discard(None)
                failed = len(all_results) - len(processed_ids)
                print(f"[INFO] Resumed {len(all_results)} samples "
                      f"({failed} failed, will re-evaluate).")
        except Exception as e:
            print(f"[WARN] Could not load existing results: {e}")
            all_results = []
            processed_ids = set()

    remaining = [s for s in samples if s.get("id") not in processed_ids]
    print(f"[INFO] Evaluating {len(remaining)} new samples "
          f"(skipping {len(processed_ids)} already done)...")

    # Evaluate each sample
    for sample_idx, sample in enumerate(
        tqdm(remaining, desc="Binary evaluation"), len(all_results) + 1
    ):
        sample_id = sample.get("id")
        if not sample_id:
            print(f"\n[WARN] Sample {sample_idx}: invalid ID, skipping.")
            continue

        try:
            # Find matching input record
            model_input = next(
                (mi for mi in model_inputs if mi.get("id") == sample_id), None
            )
            if model_input is None:
                print(f"\n[WARN] Sample {sample_idx}: no matching input for id={sample_id}")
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

            gen_frame_path = os.path.join(
                gen_dir, sample.get("generated_image", "").strip()
            )

            sample_result = {
                "id": sample_id,
                "sample_index": sample_idx,
                "instruction": instruction,
                "input_image": first_frame_path,
                "gen_image": gen_frame_path,
                "ref_text": ref_text,
                "ref_image": ref_image_path,
                "has_instruction": bool(instruction),
                "frames": [],
            }

            # Load images
            if not os.path.exists(first_frame_path):
                raise FileNotFoundError(f"Input image not found: {first_frame_path}")
            if not os.path.exists(gen_frame_path):
                raise FileNotFoundError(f"Generated image not found: {gen_frame_path}")

            first_frame = Image.open(first_frame_path)
            gen_frame = Image.open(gen_frame_path)

            ref_image = None
            if ref_image_path and os.path.isfile(ref_image_path):
                try:
                    ref_image = Image.open(ref_image_path)
                except Exception as e:
                    print(f"\n[WARN] Sample {sample_idx}: failed to load ref image: {e}")

            # Evaluate with retry
            MAX_RETRIES = 10
            result = None

            for retry in range(MAX_RETRIES):
                try:
                    result = evaluator.evaluate_frame_with_ref(
                        first_frame=first_frame,
                        target_frame=gen_frame,
                        ref_image=ref_image,
                        instruction=instruction,
                        first_frame_description="See input image",
                        expected_motion=ref_text,
                        frame_index=1,
                        prompt_template=prompt_template,
                        verbose=False,
                    )

                    if result.get("status") == "success":
                        score_info = (
                            f"  BG={result.get('Background_Consistency', 'N/A')} | "
                            f"Rule={result.get('Rule_Obey', 'N/A')} | "
                            f"Acc={result.get('Reasoning_Accuracy', 'N/A')} | "
                            f"VQ={result.get('Visual_Quality', 'N/A')}"
                        )
                        if retry > 0:
                            print(f"  [OK] Sample {sample_idx} succeeded on attempt {retry + 1}")
                        print(score_info)
                        break
                    else:
                        if retry < MAX_RETRIES - 1:
                            print(f"  [RETRY] Sample {sample_idx} attempt {retry + 1}: "
                                  f"{result.get('message', 'unknown error')}")
                            time.sleep(2)
                except Exception as e:
                    print(f"\n[ERROR] Sample {sample_idx} attempt {retry + 1}: {e}")
                    result = {"status": "error", "message": str(e)}
                    if retry < MAX_RETRIES - 1:
                        time.sleep(2)

            if result is None:
                result = {"status": "error", "message": "All retries exhausted"}

            sample_result["frames"].append(result)

            # Compute sample scores
            success_frames = [
                f for f in sample_result["frames"] if f.get("status") == "success"
            ]
            if success_frames:
                bg = [f.get("Background_Consistency", 0) for f in success_frames]
                rule = [f.get("Rule_Obey", 0) for f in success_frames]
                acc = [f.get("Reasoning_Accuracy", 0) for f in success_frames]
                vq = [f.get("Visual_Quality", 0) for f in success_frames]

                sample_result["average_background_consistency"] = sum(bg) / len(bg)
                sample_result["average_rule_obey"] = sum(rule) / len(rule)
                sample_result["average_reasoning_accuracy"] = sum(acc) / len(acc)
                sample_result["average_visual_quality"] = sum(vq) / len(vq)
                sample_result["average_score"] = (
                    sample_result["average_background_consistency"]
                    + sample_result["average_rule_obey"]
                    + sample_result["average_reasoning_accuracy"]
                    + sample_result["average_visual_quality"]
                ) / 4
                sample_result["status"] = "success"
            else:
                sample_result["average_score"] = 0
                sample_result["status"] = "error"
                sample_result["message"] = "No valid scores"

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

    # Record missing samples as 0
    for mid in missing_ids:
        mi = next((m for m in model_inputs if m.get("id") == mid), None)
        if mi:
            all_results.append({
                "id": mid,
                "sample_index": len(all_results) + 1,
                "instruction": mi.get("edit_instruction", "").strip(),
                "input_image": os.path.join(base_dir, mi.get("input_image", "").strip()),
                "gen_image": "MISSING",
                "ref_text": mi.get("ref_text", "").strip(),
                "ref_image": (
                    os.path.join(base_dir, mi.get("output_image", "").strip())
                    if mi.get("output_image") else None
                ),
                "has_instruction": bool(mi.get("edit_instruction", "")),
                "status": "missing",
                "message": "Sample missing from model output",
                "frames": [{
                    "status": "missing",
                    "Background_Consistency": 0,
                    "Rule_Obey": 0,
                    "Reasoning_Accuracy": 0,
                    "Visual_Quality": 0,
                }],
                "average_background_consistency": 0,
                "average_rule_obey": 0,
                "average_reasoning_accuracy": 0,
                "average_visual_quality": 0,
                "average_score": 0,
            })

    # Aggregate statistics
    bg_all, rule_all, acc_all, vq_all = [], [], [], []
    failed_samples, missing_samples = [], []

    for s in all_results:
        is_missing = s.get("status") == "missing"
        has_success = False
        for frame in s.get("frames", []):
            if "Background_Consistency" in frame:
                bg_all.append(frame["Background_Consistency"])
                rule_all.append(frame["Rule_Obey"])
                acc_all.append(frame["Reasoning_Accuracy"])
                vq_all.append(frame.get("Visual_Quality", 0))
                if frame.get("status") == "success":
                    has_success = True
        if is_missing:
            missing_samples.append({"id": s.get("id")})
        elif not has_success and s.get("frames"):
            failed_samples.append({
                "id": s.get("id"),
                "error": s.get("frames", [{}])[0].get("message", "unknown"),
            })

    total_expected = len(all_expected_ids)

    final_result = {
        "task_name": task_name,
        "model_name": model_name,
        "evaluation_type": "binary",
        "total_expected_samples": total_expected,
        "generated_samples": len(generated_ids),
        "missing_samples_count": len(missing_samples),
        "failed_samples_count": len(failed_samples),
        "success_samples": total_expected - len(missing_samples) - len(failed_samples),
        "total_frames": sum(len(s.get("frames", [])) for s in all_results),
        "statistics": {
            "average_background_consistency": sum(bg_all) / total_expected if total_expected else 0,
            "average_rule_obey": sum(rule_all) / total_expected if total_expected else 0,
            "average_reasoning_accuracy": sum(acc_all) / total_expected if total_expected else 0,
            "average_visual_quality": sum(vq_all) / total_expected if total_expected else 0,
        },
        "samples": all_results,
    }

    # Save
    os.makedirs(os.path.dirname(output_json) if os.path.dirname(output_json) else ".", exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(final_result, f, ensure_ascii=False, indent=2)

    # Summary
    print(f"\n{'=' * 60}")
    print(f"Binary Evaluation Complete")
    print(f"{'=' * 60}")
    print(f"Task: {task_name}  |  Model: {model_name}")
    print(f"Expected: {total_expected}  |  Generated: {len(generated_ids)}  |  "
          f"Success: {final_result['success_samples']}  |  "
          f"Missing: {len(missing_samples)}  |  Failed: {len(failed_samples)}")
    stats = final_result["statistics"]
    print(f"\nMetrics (denominator = {total_expected} total expected samples):")
    print(f"  Background Consistency : {stats['average_background_consistency']:.4f}")
    print(f"  Rule Obey              : {stats['average_rule_obey']:.4f}")
    print(f"  Reasoning Accuracy     : {stats['average_reasoning_accuracy']:.4f}")
    print(f"  Visual Quality         : {stats['average_visual_quality']:.4f}")
    print(f"\nResults saved to: {output_json}")
    print(f"{'=' * 60}")


def main():
    parser = argparse.ArgumentParser(
        description="ViGoR-Bench Binary Evaluation Runner"
    )
    parser.add_argument("--task", required=True, help="Task or subcategory name")
    parser.add_argument("--model", required=True, help="Model name")
    parser.add_argument("--benchmark-dir", required=True,
                        help="Benchmark data directory (contains records.json, images)")
    parser.add_argument("--output-dir", required=True,
                        help="Model output directory (contains generated_records.json, images)")
    parser.add_argument("--results-dir", default="./results",
                        help="Directory to save evaluation results")
    parser.add_argument("--api-key", default=None,
                        help="Gemini API key (or set GEMINI_API_KEY env var)")
    parser.add_argument("--gemini-model", default="gemini-2.5-pro",
                        help="Gemini model to use for evaluation")
    parser.add_argument("--output-json", default=None,
                        help="Custom output JSON path (overrides auto-naming)")
    args = parser.parse_args()

    # Resolve template
    templates = get_templates(args.task)
    prompt_template = templates["binary"]

    # Resolve paths
    input_json = os.path.join(args.benchmark_dir, "records.json")
    output_json_path = os.path.join(args.output_dir, "generated_records.json")

    result_path = args.output_json or os.path.join(
        args.results_dir, args.model, f"{args.task}_binary.json"
    )

    print(f"{'=' * 70}")
    print(f"ViGoR-Bench Binary Evaluation")
    print(f"{'=' * 70}")
    print(f"Task: {args.task}  |  Model: {args.model}")
    print(f"Benchmark dir : {args.benchmark_dir}")
    print(f"Output dir    : {args.output_dir}")
    print(f"Results path  : {result_path}")
    print(f"{'=' * 70}\n")

    run_binary_evaluation(
        api_key=args.api_key,
        model_input_json=input_json,
        model_output_json=output_json_path,
        output_json=result_path,
        task_name=args.task,
        model_name=args.model,
        base_dir=args.benchmark_dir,
        gen_dir=args.output_dir,
        prompt_template=prompt_template,
        gemini_model=args.gemini_model,
    )


if __name__ == "__main__":
    main()
