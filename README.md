<div align="center">

<h1>ViGoR-Bench: How Far Are Visual Generative Models<br>From Zero-Shot Visual Reasoners?</h1>

[![Paper](https://img.shields.io/badge/Paper-arXiv-red)](https://arxiv.org/abs/2603.25823)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://vincenthancoder.github.io/ViGoR-Bench/)
[![Dataset](https://img.shields.io/badge/Dataset-HuggingFace-yellow)](https://huggingface.co/datasets/VincentHancoder/ViGoR-Bench)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

**Haonan Han<sup>1,2</sup>, Jiancheng Huang<sup>2</sup>, Xiaopeng Sun<sup>2</sup>, Junyan He<sup>2,&ddagger;</sup>, Rui Yang<sup>3</sup>, Jie Hu<sup>2</sup>, Xiaojiang Peng<sup>4</sup>,**<br>**Lin Ma<sup>2</sup>, Xiaoming Wei<sup>2</sup>, Xiu Li<sup>1,&dagger;</sup>**

<sub><sup>1</sup> Tsinghua University &nbsp;&nbsp; <sup>2</sup> Meituan M17 &nbsp;&nbsp; <sup>3</sup> The University of Hong Kong &nbsp;&nbsp; <sup>4</sup> SIAT, Chinese Academy of Sciences</sub>

<sub><sup>&dagger;</sup> Corresponding author &nbsp;&nbsp; <sup>&ddagger;</sup> Project lead</sub>

<br>

<img src="assets/teaser_revised_final.png" width="100%">

</div>

## Overview

**ViGoR-Bench** is a comprehensive benchmark for evaluating visual reasoning capabilities of image and video generation models. It spans **3 reasoning categories** and **20 subcategories**:

<table>
<tr><td width="220"><sub><b>Category</b></sub></td><td><sub><b>Subcategories</b></sub></td></tr>
<tr><td><sub><b>Physical Reasoning</b></sub></td><td><sub>Sorting & Categorization, Situational Decision Making, Attribute Recognition, Object Assembly, Spatial Reasoning, Measurement & Verification</sub></td></tr>
<tr><td><sub><b>Knowledge Reasoning</b></sub></td><td><sub>Common Sense, Geography, Biology, Physics, Sports, Chemistry, History</sub></td></tr>
<tr><td><sub><b>Symbolic Reasoning</b></sub></td><td><sub>Block Building, Algebraic Calculation, Function Plotting, Jigsaw Puzzle, Klotski Puzzle, Maze Navigation, Sudoku</sub></td></tr>
</table>

Models are evaluated on **4 dimensions** (scored by Gemini as the judge):

<table>
<tr><td><sub><b>Dimension</b></sub></td><td><sub><b>Binary (0/1)</b></sub></td><td><sub><b>CoT/Video (0–100)</b></sub></td></tr>
<tr><td><sub><b>Background Consistency</b></sub></td><td><sub>Is the scene preserved?</sub></td><td><sub>% of frames with stable background</sub></td></tr>
<tr><td><sub><b>Rule Obey</b></sub></td><td><sub>Are task rules followed?</sub></td><td><sub>% of frames following rules</sub></td></tr>
<tr><td><sub><b>Reasoning Success / Accuracy</b></sub></td><td><sub>Does output match ground truth?</sub></td><td><sub>% of frames progressing toward solution</sub></td></tr>
<tr><td><sub><b>Visual Quality</b></sub></td><td><sub>Is image quality high?</sub></td><td><sub>% of frames with good visual quality</sub></td></tr>
</table>

## Evaluation Pipeline

<div align="center">
<img src="assets/pipeline-new-revised.png" width="100%">
</div>

This repository provides the **Evaluation Pipeline** (right side of the figure above). Given model outputs (single images, CoT image sequences, or videos), the pipeline uses a Multimodal LLM (Gemini) as the evaluator to score each sample along the four dimensions, producing both per-sample and aggregated metrics.

## Installation

```bash
git clone https://github.com/VincentHancoder/ViGoR-Bench-Eval.git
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
huggingface-cli download VincentHancoder/ViGoR-Bench --local-dir ./data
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

The benchmark uses a hierarchical subcategory system. You can pass subcategory names directly:

```bash
python run_binary_eval.py \
    --task Maze_Navigation \
    --model your-model \
    --benchmark-dir ./data/Maze_Navigation \
    --output-dir ./outputs/your-model/Maze_Navigation
```

The mapping from subcategories to evaluation templates is automatic (see `eval_config.py`).

## Results Format

Each evaluation produces a JSON file with the following structure:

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
├── assets/                      # Figures
└── examples/
    └── example_output.json      # Example model output format
```

## Citation

If you use ViGoR-Bench in your research, please cite:

```bibtex
@misc{han2026vigorbenchfarvisualgenerative,
      title={ViGoR-Bench: How Far Are Visual Generative Models From Zero-Shot Visual Reasoners?}, 
      author={Haonan Han and Jiancheng Huang and Xiaopeng Sun and Junyan He and Rui Yang and Jie Hu and Xiaojiang Peng and Lin Ma and Xiaoming Wei and Xiu Li},
      year={2026},
      eprint={2603.25823},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2603.25823}, 
}
```

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

