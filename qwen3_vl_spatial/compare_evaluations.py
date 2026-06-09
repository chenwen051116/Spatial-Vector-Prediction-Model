#!/usr/bin/env python3
"""Compare evaluation results between base model and spatial fine-tuned model."""

import json
from pathlib import Path


def load_metrics(path: Path) -> dict:
    """Load metrics JSON file."""
    if not path.exists():
        return None
    with path.open("r") as f:
        return json.load(f)


def compare_evaluations(base_eval_dir: Path, spatial_eval_dir: Path) -> None:
    """Load and compare metrics from both evaluations."""
    
    base_metrics = load_metrics(base_eval_dir / "metrics.json")
    spatial_metrics = load_metrics(spatial_eval_dir / "metrics.json")
    
    if base_metrics is None:
        print(f"❌ Base model metrics not found at {base_eval_dir / 'metrics.json'}")
        return
    
    if spatial_metrics is None:
        print(f"⚠️  Spatial model metrics not found at {spatial_eval_dir / 'metrics.json'}")
        spatial_metrics = {}
    
    print("\n" + "="*80)
    print("COMPARISON: Base Model vs Spatial Fine-tuned Model")
    print("="*80)
    
    # Parse success rate
    base_parse_rate = base_metrics.get("parse_success_rate", 0) * 100
    spatial_parse_rate = spatial_metrics.get("parse_success_rate", 0) * 100 if spatial_metrics else 0
    
    print("\n📊 Parse Success Rate (JSON extraction):")
    print(f"  Base Model:        {base_parse_rate:6.1f}%")
    if spatial_metrics:
        print(f"  Spatial Fine-tuned: {spatial_parse_rate:6.1f}%")
        improvement = spatial_parse_rate - base_parse_rate
        symbol = "📈" if improvement > 0 else "📉" if improvement < 0 else "➡️"
        print(f"  {symbol} Difference:        {improvement:+6.1f}%")
    
    # Vector L2 error
    base_l2_mean = base_metrics.get("vector_l2_error_mean")
    spatial_l2_mean = spatial_metrics.get("vector_l2_error_mean") if spatial_metrics else None
    
    if base_l2_mean is not None:
        print("\n📐 Vector L2 Error (Mean):")
        print(f"  Base Model:        {base_l2_mean:8.4f} m")
        if spatial_l2_mean is not None:
            improvement = base_l2_mean - spatial_l2_mean
            symbol = "✅" if improvement > 0 else "❌" if improvement < 0 else "➡️"
            pct_improvement = (improvement / base_l2_mean * 100) if base_l2_mean > 0 else 0
            print(f"  Spatial Fine-tuned: {spatial_l2_mean:8.4f} m")
            print(f"  {symbol} Improvement:      {improvement:+8.4f} m ({pct_improvement:+6.1f}%)")
    
    # Vector L2 error (median)
    base_l2_median = base_metrics.get("vector_l2_error_median")
    spatial_l2_median = spatial_metrics.get("vector_l2_error_median") if spatial_metrics else None
    
    if base_l2_median is not None:
        print("\n📐 Vector L2 Error (Median):")
        print(f"  Base Model:        {base_l2_median:8.4f} m")
        if spatial_l2_median is not None:
            improvement = base_l2_median - spatial_l2_median
            symbol = "✅" if improvement > 0 else "❌" if improvement < 0 else "➡️"
            pct_improvement = (improvement / base_l2_median * 100) if base_l2_median > 0 else 0
            print(f"  Spatial Fine-tuned: {spatial_l2_median:8.4f} m")
            print(f"  {symbol} Improvement:      {improvement:+8.4f} m ({pct_improvement:+6.1f}%)")
    
    # Axis-wise MAE
    base_axis_mae = base_metrics.get("vector_axis_mae_xyz")
    spatial_axis_mae = spatial_metrics.get("vector_axis_mae_xyz") if spatial_metrics else None
    
    if base_axis_mae is not None:
        print("\n📏 Vector Axis-wise MAE (X, Y, Z):")
        print(f"  Base Model:        [{base_axis_mae[0]:8.4f}, {base_axis_mae[1]:8.4f}, {base_axis_mae[2]:8.4f}] m")
        if spatial_axis_mae is not None:
            improvements = [base_axis_mae[i] - spatial_axis_mae[i] for i in range(3)]
            axes = ['X', 'Y', 'Z']
            print(f"  Spatial Fine-tuned: [{spatial_axis_mae[0]:8.4f}, {spatial_axis_mae[1]:8.4f}, {spatial_axis_mae[2]:8.4f}] m")
            for i, (axis, imp) in enumerate(zip(axes, improvements)):
                symbol = "✅" if imp > 0 else "❌" if imp < 0 else "➡️"
                print(f"  {symbol} {axis}-axis:        {imp:+8.4f} m")
    
    # Distance error
    base_dist_mean = base_metrics.get("distance_abs_error_mean")
    spatial_dist_mean = spatial_metrics.get("distance_abs_error_mean") if spatial_metrics else None
    
    if base_dist_mean is not None:
        print("\n📏 Distance Absolute Error (Mean):")
        print(f"  Base Model:        {base_dist_mean:8.4f} m")
        if spatial_dist_mean is not None:
            improvement = base_dist_mean - spatial_dist_mean
            symbol = "✅" if improvement > 0 else "❌" if improvement < 0 else "➡️"
            pct_improvement = (improvement / base_dist_mean * 100) if base_dist_mean > 0 else 0
            print(f"  Spatial Fine-tuned: {spatial_dist_mean:8.4f} m")
            print(f"  {symbol} Improvement:      {improvement:+8.4f} m ({pct_improvement:+6.1f}%)")
    
    # Summary
    print("\n" + "="*80)
    print("📝 Summary:")
    print("="*80)
    base_samples = base_metrics.get("num_rows", 0)
    spatial_samples = spatial_metrics.get("num_rows", 0) if spatial_metrics else 0
    
    print(f"Total samples evaluated: Base={base_samples}, Spatial={spatial_samples}")
    
    if spatial_metrics:
        print("\n✨ Spatial fine-tuning shows improvement in:")
        improvements = []
        if spatial_parse_rate > base_parse_rate:
            improvements.append(f"  • Parse success rate: {spatial_parse_rate - base_parse_rate:+.1f}%")
        if spatial_l2_mean and base_l2_mean and spatial_l2_mean < base_l2_mean:
            improvements.append(f"  • Vector L2 error: {base_l2_mean - spatial_l2_mean:+.4f} m")
        if spatial_dist_mean and base_dist_mean and spatial_dist_mean < base_dist_mean:
            improvements.append(f"  • Distance error: {base_dist_mean - spatial_dist_mean:+.4f} m")
        
        if improvements:
            for imp in improvements:
                print(imp)
        else:
            print("  (Check metrics above for details)")
    
    print("\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Compare evaluation results between base and spatial fine-tuned models."
    )
    parser.add_argument(
        "--base-eval-dir",
        type=Path,
        default=Path("qwen3_vl_spatial/eval/base_model"),
        help="Directory with base model evaluation results.",
    )
    parser.add_argument(
        "--spatial-eval-dir",
        type=Path,
        default=Path("qwen3_vl_spatial/eval/run1"),
        help="Directory with spatial fine-tuned model evaluation results.",
    )
    
    args = parser.parse_args()
    compare_evaluations(args.base_eval_dir, args.spatial_eval_dir)
