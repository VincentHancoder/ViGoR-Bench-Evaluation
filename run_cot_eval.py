#!/usr/bin/env python3
"""
Chain-of-Thought (CoT) evaluation runner for ViGoR-Bench.

Evaluates multi-step image sequence outputs from CoT models.
Each sample's generated_cot_list (list of intermediate images) is scored
on four dimensions: Background Consistency, Rule Obey, Beneficial Action,
and Visual Quality (each scored 0-100).

Usage:
    python run_cot_eval.py \
        --task maze_navigation \
        --model Bagel-thinking \
        --benchmark-dir ./data/maze_navigation \
        --output-dir ./data/model_outputs/Bagel-thinking/maze_navigation \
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


def run_cot_evaluation(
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
    Run CoT evaluation on model outputs (image sequences).

    Args:
        api_key: Gemini API key.
        model_input_json: Path to benchmark records.json.
        model_output_json: Path to model's generated_records.json.
        output_json: Path to save evaluation results.
        task_name: Task name for labeling.
        model_name: Model name for labeling.
        base_dir: Base directory for benchmark data.
        gen_dir: Directory containing model-generated image sequences.
        prompt_template: The CoT evaluation prompt template.
        gemini_model: Gemini model name for evaluation.
    """
    # Auto-generate output filename
    if output_json is None:
        if task_name and model_name:
            output_json = f"{task_name}_{model_name}_cot.json"
        else:
            output_json = "cot_evaluation_results.json"

    # Initialize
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
                print(f"[INFO] Resumed {len(processed_ids)} successful samples.")
        except Exception as e:
            print(f"[WARN] Could not load existing results: {e}")

    remaining = [s for s in samples if s.get("id") not in processed_ids]
    print(f"[INFO] Evaluating {len(remaining)} new samples...")

    # Evaluate each sample
    for sample_idx, sample in enumerate(
        tqdm(remaining, desc="CoT evaluation"), len(all_results) + 1
    ):
        sample_id = sample.get("id")
        if not sample_id:
            continue

        try:
            model_input = next(
                (mi for mi in model_inputs if mi.get("id") == sample_id), None
            )
            if model_input is None:
                print(f"\n[WARN] No matching input for id={sample_id}")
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

            # Build list of generated CoT images
            generated_cot_list = sample.get("generated_cot_list", [])
            gen_image_paths = [
                os.path.join(gen_dir, p.strip()) for p in generated_cot_list
            ]

            sample_result = {
                "id": sample_id,
                "sample_index": sample_idx,
                "instruction": instruction,
                "input_image": first_frame_path,
                "gen_image": gen_image_paths,
                "ref_text": ref_text,
                "ref_image": ref_image_path,
                "has_instruction": bool(instruction),
                "frames": [],
            }

            # Load images
            if not os.path.exists(first_frame_path):
                raise FileNotFoundError(f"Input image not found: {first_frame_path}")
            if not gen_image_paths or not os.path.exists(gen_image_paths[0]):
                raise FileNotFoundError(
                    f"Generated CoT images not found: {gen_image_paths[:1]}"
                )

            first_frame = Image.open(first_frame_path)
            gen_frame_list = [Image.open(p) for p in gen_image_paths]

            ref_image = None
            if ref_image_path and os.path.isfile(ref_image_path):
                try:
                    ref_image = Image.open(ref_image_path)
                except Exception as e:
                    print(f"  [WARN] Failed to load ref image: {e}")

            # Evaluate with retry
            MAX_RETRIES = 10
            result = None

            for retry in range(MAX_RETRIES):
                try:
                    result = evaluator.evaluate_frame_cot_with_ref(
                        first_frame=first_frame,
                        target_frame=gen_frame_list,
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
                            f"Beneficial={result.get('Beneficial_Action', result.get('Reasoning_Accuracy', 'N/A'))} | "
                            f"VQ={result.get('Visual_Quality', 'N/A')}"
                        )
                        if retry > 0:
                            print(f"  [OK] Sample {sample_idx} succeeded on attempt {retry + 1}")
                        print(score_info)
                        break
                    else:
                        if retry < MAX_RETRIES - 1:
                            print(f"  [RETRY] Sample {sample_idx} attempt {retry + 1}: "
                                  f"{result.get('message', 'unknown')}")
                            time.sleep(2)
                except Exception as e:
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
                acc = [
                    f.get("Beneficial_Action", f.get("Reasoning_Accuracy", 0))
                    for f in success_frames
                ]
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

            all_results.append(sample_result)

        except Exception as e:
            print(f"\n[ERROR] Sample {sample_idx}: {e}")
            continue
        finally:
            time.sleep(1)

    # Record missing samples
    for mid in missing_ids:
        mi = next((m for m in model_inputs if m.get("id") == mid), None)
        if mi:
            all_results.append({
                "id": mid,
                "sample_index": len(all_results) + 1,
                "instruction": mi.get("edit_instruction", "").strip(),
                "input_image": os.path.join(base_dir, mi.get("input_image", "").strip()),
                "gen_image": [],
                "ref_text": mi.get("ref_text", "").strip(),
                "ref_image": (
                    os.path.join(base_dir, mi.get("output_image", "").strip())
                    if mi.get("output_image") else None
                ),
                "status": "missing",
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
    failed_samples, missing_samples_list = [], []

    for s in all_results:
        is_missing = s.get("status") == "missing"
        has_success = False
        has_frames = len(s.get("frames", [])) > 0

        if has_frames:
            for frame in s.get("frames", []):
                if "Background_Consistency" in frame:
                    bg_all.append(frame["Background_Consistency"])
                    rule_all.append(frame["Rule_Obey"])
                    if "Beneficial_Action" in frame:
                        acc_all.append(frame["Beneficial_Action"])
                    elif "Reasoning_Accuracy" in frame:
                        acc_all.append(frame["Reasoning_Accuracy"])
                    else:
                        acc_all.append(0)
                    vq_all.append(frame.get("Visual_Quality", 0))
                    if frame.get("status") == "success":
                        has_success = True
        else:
            bg_all.append(0)
            rule_all.append(0)
            acc_all.append(0)
            vq_all.append(0)

        if is_missing:
            missing_samples_list.append({"id": s.get("id")})
        elif not has_success:
            failed_samples.append({"id": s.get("id")})

    total_expected = len(all_expected_ids)

    final_result = {
        "task_name": task_name,
        "model_name": model_name,
        "evaluation_type": "cot",
        "total_expected_samples": total_expected,
        "generated_samples": len(generated_ids),
        "missing_samples_count": len(missing_samples_list),
        "failed_samples_count": len(failed_samples),
        "success_samples": total_expected - len(missing_samples_list) - len(failed_samples),
        "total_frames": sum(len(s.get("frames", [])) for s in all_results),
        "statistics": {
            "average_background_consistency": sum(bg_all) / total_expected if total_expected else 0,
            "average_rule_obey": sum(rule_all) / total_expected if total_expected else 0,
            "average_reasoning_accuracy": sum(acc_all) / total_expected if total_expected else 0,
            "average_visual_quality": sum(vq_all) / total_expected if total_expected else 0,
        },
        "samples": all_results,
    }

    os.makedirs(os.path.dirname(output_json) if os.path.dirname(output_json) else ".", exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(final_result, f, ensure_ascii=False, indent=2)

    # Summary
    stats = final_result["statistics"]
    print(f"\n{'=' * 60}")
    print(f"CoT Evaluation Complete")
    print(f"{'=' * 60}")
    print(f"Task: {task_name}  |  Model: {model_name}")
    print(f"Expected: {total_expected}  |  Success: {final_result['success_samples']}  |  "
          f"Missing: {len(missing_samples_list)}  |  Failed: {len(failed_samples)}")
    print(f"\nMetrics:")
    print(f"  Background Consistency : {stats['average_background_consistency']:.4f}")
    print(f"  Rule Obey              : {stats['average_rule_obey']:.4f}")
    print(f"  Reasoning Accuracy     : {stats['average_reasoning_accuracy']:.4f}")
    print(f"  Visual Quality         : {stats['average_visual_quality']:.4f}")
    print(f"\nResults saved to: {output_json}")
    print(f"{'=' * 60}")


def main():
    parser = argparse.ArgumentParser(
        description="ViGoR-Bench CoT Evaluation Runner"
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
    parser.add_argument("--output-json", default=None,
                        help="Custom output JSON path")
    args = parser.parse_args()

    templates = get_templates(args.task)
    prompt_template = templates["cot"]

    input_json = os.path.join(args.benchmark_dir, "records.json")
    output_json_path = os.path.join(args.output_dir, "generated_records.json")
    result_path = args.output_json or os.path.join(
        args.results_dir, args.model, f"{args.task}_cot.json"
    )

    print(f"{'=' * 70}")
    print(f"ViGoR-Bench CoT Evaluation")
    print(f"{'=' * 70}")
    print(f"Task: {args.task}  |  Model: {args.model}")
    print(f"{'=' * 70}\n")

    run_cot_evaluation(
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
