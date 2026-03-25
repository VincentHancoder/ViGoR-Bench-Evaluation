#!/usr/bin/env python3
"""
Aggregate evaluation results across tasks for a given model.

Reads per-task evaluation result JSONs and produces an average_results.json
summarizing the model's performance.

Usage:
    python generate_average_results.py --model flux-kontext --results-dir ./results
    python generate_average_results.py --model kling-v1-6 --results-dir ./results --eval-type video
"""

import argparse
import json
import os
import sys

from eval_config import ALL_TASKS, ALL_SUBCATEGORIES, SUBCATEGORY_TO_TASK


def generate_average_results(
    model_name: str,
    results_dir: str = "./results",
    eval_type: str = "binary",
    task_list: list = None,
):
    """
    Generate average_results.json for a given model.

    Args:
        model_name: Name of the model (must match the folder name in results_dir).
        results_dir: Root directory for evaluation results.
        eval_type: Evaluation type — "binary", "cot", or "video".
        task_list: List of task/subcategory names. Defaults to ALL_TASKS.
    """
    eval_path = os.path.join(results_dir, model_name)

    if not os.path.exists(eval_path):
        print(f"[ERROR] Evaluation directory not found: {eval_path}")
        return

    if task_list is None:
        task_list = ALL_TASKS

    task_details = {}
    completed_tasks = []
    missing_tasks = []

    all_bg, all_rule, all_acc, all_vq = [], [], [], []

    for task_name in task_list:
        result_file = os.path.join(eval_path, f"{task_name}_{eval_type}.json")

        if os.path.exists(result_file):
            try:
                with open(result_file, "r", encoding="utf-8") as f:
                    result = json.load(f)

                stats = result.get("statistics", {})
                total_samples = result.get("total_expected_samples", 0)
                success_samples = result.get("success_samples", 0)

                # Determine the accuracy field name based on eval type
                if eval_type in ("cot", "video"):
                    acc_key = "average_beneficial_action"
                    if acc_key not in stats:
                        acc_key = "average_reasoning_accuracy"
                else:
                    acc_key = "average_reasoning_accuracy"

                task_details[task_name] = {
                    "background_consistency": stats.get("average_background_consistency", 0),
                    "rule_obey": stats.get("average_rule_obey", 0),
                    "reasoning_accuracy": stats.get(acc_key, 0),
                    "visual_quality": stats.get("average_visual_quality", 0),
                    "evaluation_type": eval_type,
                    "success_samples": success_samples,
                    "total_expected_samples": total_samples,
                }

                # Collect per-sample scores for weighted average
                for sample in result.get("samples", []):
                    all_bg.append(sample.get("average_background_consistency", 0))
                    all_rule.append(sample.get("average_rule_obey", 0))
                    # Handle both field names
                    acc_val = sample.get(
                        "average_beneficial_action",
                        sample.get("average_reasoning_accuracy", 0),
                    )
                    all_acc.append(acc_val)
                    all_vq.append(sample.get("average_visual_quality", 0))

                completed_tasks.append(task_name)
                print(f"  [OK] {task_name}: {success_samples}/{total_samples} samples")

            except Exception as e:
                print(f"  [WARN] Failed to load {task_name}: {e}")
                missing_tasks.append(task_name)
        else:
            missing_tasks.append(task_name)
            print(f"  [MISS] {result_file}")

    # Overall averages
    total_samples = len(all_bg)
    if total_samples > 0:
        avg_bg = sum(all_bg) / total_samples
        avg_rule = sum(all_rule) / total_samples
        avg_acc = sum(all_acc) / total_samples
        avg_vq = sum(all_vq) / total_samples
    else:
        avg_bg = avg_rule = avg_acc = avg_vq = 0

    overall_average = (avg_bg + avg_rule + avg_acc + avg_vq) / 4

    average_results = {
        "model_name": model_name,
        "evaluation_type": eval_type,
        "total_tasks": len(task_list),
        "completed_tasks": len(completed_tasks),
        "missing_tasks": missing_tasks,
        "total_samples": total_samples,
        "average_scores": {
            "average_background_consistency": avg_bg,
            "average_rule_obey": avg_rule,
            "average_reasoning_accuracy": avg_acc,
            "average_visual_quality": avg_vq,
        },
        "overall_average": overall_average,
        "task_details": task_details,
    }

    output_path = os.path.join(eval_path, "average_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(average_results, f, ensure_ascii=False, indent=2)

    # Print summary
    print(f"\n{'=' * 60}")
    print(f"Average Results Summary")
    print(f"{'=' * 60}")
    print(f"Model: {model_name}")
    print(f"Eval Type: {eval_type}")
    print(f"Completed: {len(completed_tasks)}/{len(task_list)} tasks")
    print(f"Total Samples: {total_samples}")
    print(f"\nOverall Metrics:")
    print(f"  Background Consistency : {avg_bg:.4f}")
    print(f"  Rule Obey              : {avg_rule:.4f}")
    print(f"  Reasoning Accuracy     : {avg_acc:.4f}")
    print(f"  Visual Quality         : {avg_vq:.4f}")
    print(f"  Overall Average        : {overall_average:.4f}")

    print(f"\nPer-task breakdown:")
    for task_name, details in task_details.items():
        task_avg = (
            details["background_consistency"]
            + details["rule_obey"]
            + details["reasoning_accuracy"]
            + details["visual_quality"]
        ) / 4
        print(
            f"  {task_name:30s}: BG={details['background_consistency']:.2f}  "
            f"Rule={details['rule_obey']:.2f}  "
            f"Acc={details['reasoning_accuracy']:.2f}  "
            f"VQ={details['visual_quality']:.2f}  | Avg={task_avg:.2f}"
        )

    print(f"\nSaved to: {output_path}")
    print(f"{'=' * 60}")


def main():
    parser = argparse.ArgumentParser(
        description="ViGoR-Bench Results Aggregation"
    )
    parser.add_argument("--model", required=True, help="Model name")
    parser.add_argument("--results-dir", default="./results",
                        help="Root results directory (default: ./results)")
    parser.add_argument("--eval-type", default="binary",
                        choices=["binary", "cot", "video"],
                        help="Evaluation type to aggregate (default: binary)")
    parser.add_argument("--use-subcategories", action="store_true",
                        help="Use ViGoR-Bench subcategory names instead of task names")
    args = parser.parse_args()

    task_list = ALL_SUBCATEGORIES if args.use_subcategories else ALL_TASKS

    generate_average_results(
        model_name=args.model,
        results_dir=args.results_dir,
        eval_type=args.eval_type,
        task_list=task_list,
    )


if __name__ == "__main__":
    main()
