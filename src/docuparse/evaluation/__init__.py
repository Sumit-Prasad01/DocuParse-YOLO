"""Model discovery, test evaluation, category breakdown, and failure analysis."""

from docuparse.evaluation.analysis import (
    box_iou,
    build_comparison_dataframe,
    find_hardest_pages,
    plot_per_class_comparison,
    render_qualitative_comparisons,
)
from docuparse.evaluation.discovery import discover_checkpoints, resolve_models, sha256_file
from docuparse.evaluation.evaluator import (
    evaluate_by_category,
    evaluate_models,
    sanitize_model_name,
    write_eval_reports,
)

__all__ = [
    "box_iou",
    "build_comparison_dataframe",
    "discover_checkpoints",
    "evaluate_by_category",
    "evaluate_models",
    "find_hardest_pages",
    "plot_per_class_comparison",
    "render_qualitative_comparisons",
    "resolve_models",
    "sanitize_model_name",
    "sha256_file",
    "write_eval_reports",
]
