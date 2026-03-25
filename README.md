# ViGoR-Bench Evaluation Pipeline

[![Paper](https://img.shields.io/badge/Paper-arXiv-red)](https://arxiv.org/abs/XXXX.XXXXX)
[![Dataset](https://img.shields.io/badge/Dataset-HuggingFace-yellow)](https://huggingface.co/datasets/XXXX/ViGoR-Bench)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

Official evaluation pipeline for **ViGoR-Bench** (Visual Generation-of-Reasoning Benchmark), a comprehensive benchmark for evaluating visual reasoning capabilities of image/video generation models.

## Overview

ViGoR-Bench evaluates models across **3 reasoning categories** and **20 subcategories**:

| Category | Subcategories |
|---|---|
| **Physical Reasoning** | Sorting & Categorization, Situational Decision Making, Attribute Recognition, Object Assembly, Spatial Reasoning, Measurement & Verification |
| **Knowledge Reasoning** | Common Sense, Geography, Biology, Physics, Sports, Chemistry, History |
| **Symbolic Reasoning** | Block Building, Algebraic Calculation, Function Plotting, Jigsaw Puzzle, Klotski Puzzle, Maze Navigation, Sudoku |

Models are evaluated on **4 dimensions** (scored by Gemini as the judge):

| Dimension | Binary (0/1) | CoT/Video (0–100) |
|---|---|---|
| **Background Consistency** | Is the scene preserved? | % of frames with stable background |
| **Rule Obey** | Are task rules followed? | % of frames following rules |
| **Reasoning Accuracy / Beneficial Action** | Does output match ground truth? | % of frames progressing toward solution |
| **Visual Quality** | Is image quality high? | % of frames with good visual quality |

## Installation

```bash
git clone https://github.com/XXXX/ViGoR-Bench-Eval.git
cd ViGoR-Bench-Eval
pip install -r requirements.txt
```

## Quick Start

### 1. Get a Gemini API Key

Obtain an API key from [Google AI Studio](https://aistudio.google.com/apikey) and set it:

```bash
export GEMINI_API_KEY="your-api-key-here"
```

### 2. Download Benchmark Data

Download the ViGoR-Bench dataset from HuggingFace:

```bash
# Example using huggingface-cli
huggingface-cli download XXXX/ViGoR-Bench --local-dir ./data
```

### 3. Run Evaluation

```bash
# Binary evaluation (single-image models)
python run_binary_eval.py \
    --task maze_navigation \
    --model your-model-name \
    --benchmark-dir ./data/maze_navigation \
    --output-dir ./outputs/your-model-name/maze_navigation

# CoT evaluation (chain-of-thought models)
python run_cot_eval.py \
    --task maze_navigation \
    --model your-model-name \
    --benchmark-dir ./data/maze_navigation \
    --output-dir ./outputs/your-model-name/maze_navigation

# Video evaluation (video generation models)
python run_video_eval.py \
    --task maze_navigation \
    --model your-model-name \
    --benchmark-dir ./data/maze_navigation \
    --output-dir ./outputs/your-model-name/maze_navigation
```

### 4. Aggregate Results

```bash
python generate_average_results.py --model your-model-name --results-dir ./results
```

## Data Preparation

### Benchmark Data Structure

```
data/
├── maze_navigation/
│   ├── records.json          # Benchmark records with instructions & ground truth
│   ├── input_image_001.png   # Input images
│   ├── output_image_001.png  # Ground truth reference images
│   └── ...
├── world_knowledge/
│   ├── records.json
│   └── ...
└── ... (other tasks)
```

### Model Output Format

Your model should produce a `generated_records.json` in the output directory.
See [`examples/example_output.json`](examples/example_output.json) for the expected format.

**Binary models** (single output image):
```json
[
  {"id": "case_0001", "generated_image": "output_0001.png"},
  {"id": "case_0002", "generated_image": "output_0002.png"}
]
```

**CoT models** (step-by-step image sequence):
```json
[
  {"id": "case_0001", "generated_cot_list": ["step1.png", "step2.png", "step3.png"]},
  {"id": "case_0002", "generated_cot_list": ["step1.png", "step2.png"]}
]
```

**Video models** (video output):
```json
[
  {"id": "case_0001", "generated_video": "output_0001.mp4"},
  {"id": "case_0002", "generated_video": "output_0002.mp4"}
]
```

## Evaluation Modes

### Binary Evaluation (`run_binary_eval.py`)

For single-image generation models. Compares one output image against the input and ground truth.

```bash
python run_binary_eval.py \
    --task world_knowledge \
    --model gptimage \
    --benchmark-dir ./data/world_knowledge \
    --output-dir ./outputs/gptimage/world_knowledge \
    --results-dir ./results \
    --gemini-model gemini-2.5-pro
```

### CoT Evaluation (`run_cot_eval.py`)

For models that output step-by-step reasoning as image sequences.

```bash
python run_cot_eval.py \
    --task sudoku_solver \
    --model Bagel-thinking \
    --benchmark-dir ./data/sudoku_solver \
    --output-dir ./outputs/Bagel-thinking/sudoku_solver \
    --results-dir ./results
```

### Video Evaluation (`run_video_eval.py`)

For video generation models. Supports full video or frame extraction.

```bash
# Full video mode (default — sends base64-encoded video to Gemini)
python run_video_eval.py \
    --task maze_navigation \
    --model kling-v1-6 \
    --benchmark-dir ./data/maze_navigation \
    --output-dir ./outputs/kling-v1-6/maze_navigation

# Frame extraction mode (extracts keyframes, sends as image sequence)
python run_video_eval.py \
    --task maze_navigation \
    --model kling-v1-6 \
    --benchmark-dir ./data/maze_navigation \
    --output-dir ./outputs/kling-v1-6/maze_navigation \
    --use-frame-extraction --num-frames 8
```

## Using ViGoR-Bench Subcategories

The benchmark uses a new subcategory system. You can pass subcategory names directly:

```bash
python run_binary_eval.py \
    --task Maze_Navigation \
    --model your-model \
    --benchmark-dir ./data/Maze_Navigation \
    --output-dir ./outputs/your-model/Maze_Navigation
```

The mapping from subcategories to evaluation templates is automatic (see `eval_config.py`).

## Results Format

Each evaluation produces a JSON file with this structure:

```json
{
  "task_name": "maze_navigation",
  "model_name": "flux-kontext",
  "evaluation_type": "binary",
  "total_expected_samples": 100,
  "generated_samples": 98,
  "success_samples": 95,
  "missing_samples_count": 2,
  "failed_samples_count": 3,
  "statistics": {
    "average_background_consistency": 0.85,
    "average_rule_obey": 0.72,
    "average_reasoning_accuracy": 0.65,
    "average_visual_quality": 0.90
  },
  "samples": [ ... ]
}
```

## File Structure

```
ViGoR-Bench-Eval/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── eval_config.py               # Task/template configuration
├── gemini_client.py             # Gemini API client
├── prompts.py                   # All evaluation prompt templates
├── evaluator.py                 # KeyframeEvaluator class
├── run_binary_eval.py           # Binary evaluation runner
├── run_cot_eval.py              # CoT evaluation runner
├── run_video_eval.py            # Video evaluation runner
├── generate_average_results.py  # Results aggregation
└── examples/
    └── example_output.json      # Example model output format
```

## Citation

If you use ViGoR-Bench in your research, please cite:

```bibtex
@article{vigor-bench,
  title={ViGoR-Bench: A Comprehensive Benchmark for Visual Generation of Reasoning},
  author={...},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2025}
}
```

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.
