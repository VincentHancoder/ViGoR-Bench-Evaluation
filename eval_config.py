"""
Evaluation configuration for ViGoR-Bench.

Defines task lists, model categories, and subcategory-to-task mappings.
All paths are configured via CLI arguments — no hardcoded paths.
"""

from prompts import TASK_TEMPLATES, SUBCATEGORY_TO_TASK

# ============================================================================
# Task Configuration — All evaluation tasks (original task names)
# ============================================================================
ALL_TASKS = [
    "maze_navigation",
    "algebra_solution",
    "world_knowledge",
    "sudoku_solver",
    "jigsaw_restoration",
    "blocks_builder",
    "curved_drawing",
    "embodied_action",
    "huarong_road",
]

# ============================================================================
# ViGoR-Bench Subcategories (new classification)
# ============================================================================
PHYSICAL_REASONING_SUBCATEGORIES = [
    "Sorting_and_Categorization",
    "Situational_Decision_Making",
    "Attribute_Recognition",
    "Object_Assembly",
    "Spatial_Reasoning",
    "Measurement_and_Verification",
]

KNOWLEDGE_REASONING_SUBCATEGORIES = [
    "Common_Sense",
    "Geography",
    "Biology",
    "Physics",
    "Sports",
    "Chemistry",
    "History",
]

SYMBOLIC_REASONING_SUBCATEGORIES = [
    "Block_Building",
    "Algebraic_Calculation",
    "Function_Plotting",
    "Jigsaw_Puzzle",
    "Klotski_Puzzle",
    "Maze_Navigation",
    "Sudoku",
]

ALL_SUBCATEGORIES = (
    PHYSICAL_REASONING_SUBCATEGORIES
    + KNOWLEDGE_REASONING_SUBCATEGORIES
    + SYMBOLIC_REASONING_SUBCATEGORIES
)

# ============================================================================
# Example Model Categories (for reference — customize as needed)
# ============================================================================

# Video generation models
VIDEO_MODELS = [
    "sora-2-video",
    "veo3-landscape-fl-video",
    "kling-v1-6",
    "seedance-pro-fast",
    "wanx",
]

# Chain-of-thought (CoT) models
COT_MODELS = [
    "Bagel-thinking",
    "zebra-cot",
    "Unicot",
    "gemini-2.5-flash-image_COT",
    "gptimage-cot",
    "gemini-3-pro-image-preview_COT",
]

# Single-image generation models
SINGLE_IMAGE_MODELS = [
    "Bagel",
    "DIMOO_512",
    "flux2",
    "flux-kontext",
    "gemini-2.5-flash-image",
    "gemini-3-pro-image-preview",
    "gptimage",
    "HiDream",
    "ICEdit",
    "LongCat-Image-Edit",
    "Omnigen2",
    "Ovis",
    "qwen-image-edit",
    "seedream-4.0",
    "Step1X-Edit",
    "UniPic2_512",
    "UniWorldV1_1024",
]

ALL_MODELS = VIDEO_MODELS + COT_MODELS + SINGLE_IMAGE_MODELS


# ============================================================================
# Helper functions
# ============================================================================

def get_task_for_subcategory(subcategory: str) -> str:
    """
    Map a ViGoR-Bench subcategory name to the internal task name used
    for template selection.

    Args:
        subcategory: e.g. "Maze_Navigation", "Common_Sense", "Object_Assembly"

    Returns:
        Internal task name, e.g. "maze_navigation", "world_knowledge"
    """
    task = SUBCATEGORY_TO_TASK.get(subcategory)
    if task is None:
        raise ValueError(
            f"Unknown subcategory '{subcategory}'. "
            f"Available: {list(SUBCATEGORY_TO_TASK.keys())}"
        )
    return task


def get_templates(task_or_subcategory: str) -> dict:
    """
    Get {"binary": ..., "cot": ...} templates for either an internal task
    name or a ViGoR-Bench subcategory name.

    Args:
        task_or_subcategory: e.g. "maze_navigation" or "Maze_Navigation"

    Returns:
        Dict with "binary" and "cot" template strings.
    """
    # Try direct task name first
    if task_or_subcategory in TASK_TEMPLATES:
        return TASK_TEMPLATES[task_or_subcategory]

    # Try subcategory mapping
    task = SUBCATEGORY_TO_TASK.get(task_or_subcategory)
    if task and task in TASK_TEMPLATES:
        return TASK_TEMPLATES[task]

    raise ValueError(
        f"Unknown task or subcategory: '{task_or_subcategory}'. "
        f"Available tasks: {list(TASK_TEMPLATES.keys())}. "
        f"Available subcategories: {list(SUBCATEGORY_TO_TASK.keys())}."
    )


if __name__ == "__main__":
    print(f"Total tasks: {len(ALL_TASKS)}")
    print(f"Total subcategories: {len(ALL_SUBCATEGORIES)}")
    print(f"Total models: {len(ALL_MODELS)}")
    print(f"  Video models: {len(VIDEO_MODELS)}")
    print(f"  CoT models: {len(COT_MODELS)}")
    print(f"  Single-image models: {len(SINGLE_IMAGE_MODELS)}")
    print(f"\nSubcategory -> Task mapping:")
    for subcat, task in SUBCATEGORY_TO_TASK.items():
        print(f"  {subcat:40s} -> {task}")
