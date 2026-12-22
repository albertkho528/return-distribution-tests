"""Standardized CSV and booktabs LaTeX table exporters."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from .config import DEFAULT_CONFIG, ProjectConfig


def save_table(
    df: pd.DataFrame,
    stem: str,
    caption: str = "",
    label: str = "",
    float_format: str = "%.4f",
    cfg: ProjectConfig = DEFAULT_CONFIG,
    print_view: pd.DataFrame | None = None,
) -> tuple[Path, Path]:
    """Save a DataFrame as both CSV and booktabs-formatted LaTeX under outputs/tables/."""
    cfg.output_tables.mkdir(parents=True, exist_ok=True)
    csv_path = cfg.output_tables / f"{stem}.csv"
    tex_path = cfg.output_tables / f"{stem}.tex"

    df.to_csv(csv_path, index=False, lineterminator="\n")

    view = df if print_view is None else print_view
    latex_body = view.to_latex(
        index=False,
        na_rep="--",
        float_format=lambda x: float_format % x,
        escape=True,
    )
    if caption or label:
        lines = [r"\begin{table}[!htbp]", r"\centering", r"\small"]
        if caption:
            lines.append(rf"\caption{{{caption}}}")
        if label:
            lines.append(rf"\label{{{label}}}")
        lines.append(r"\resizebox{\linewidth}{!}{%")
        lines.append(latex_body.strip())
        lines.append("}")
        lines.append(r"\end{table}")
        tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        tex_path.write_text(latex_body, encoding="utf-8")

    return csv_path, tex_path
