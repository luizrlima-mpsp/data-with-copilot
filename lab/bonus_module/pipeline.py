"""ETL bônus para validar e resumir os dados locais de vinhos."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lab.eda_module.analysis import missing_values_report, rating_stats_by_variety
from lab.pandas_module.transformations import clean_ratings, load_wines

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "lab" / "data" / "train_sample.csv"
OUTPUT_DIR = PROJECT_ROOT / "lab" / "outputs" / "bonus"
REQUIRED_COLUMNS = {"name", "region", "variety", "rating", "notes"}
OUTPUT_FILES = ("summary.csv", "summary.md")


def _clear_previous_outputs() -> None:
    for filename in OUTPUT_FILES:
        (OUTPUT_DIR / filename).unlink(missing_ok=True)


def _markdown_cell(value: object) -> str:
    return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _build_markdown(
    summary: pd.DataFrame,
    rows_read: int,
    rows_after_cleaning: int,
    ratings_removed: int,
    varieties_filled: int,
) -> str:
    lines = [
        "# Resumo do ETL de vinhos",
        "",
        f"- Linhas lidas: {rows_read}",
        f"- Linhas após limpeza: {rows_after_cleaning}",
        f"- Ratings removidos: {ratings_removed}",
        f"- Variedades preenchidas com `Unknown`: {varieties_filled}",
        "",
        "| variety | wine_count | avg_rating |",
        "| --- | ---: | ---: |",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {_markdown_cell(row.variety)} | {int(row.wine_count)} | {float(row.avg_rating):.2f} |"
        )
    return "\n".join(lines) + "\n"


def run_pipeline(input_path: Path = DEFAULT_INPUT) -> tuple[Path, Path]:
    """Valida a entrada, transforma os dados e grava os relatórios do ETL."""
    _clear_previous_outputs()

    if not input_path.is_file():
        raise FileNotFoundError(f"Arquivo de entrada não encontrado: {input_path}")

    try:
        wines = load_wines(str(input_path))
    except (OSError, UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise ValueError(f"Não foi possível ler o CSV de entrada '{input_path}': {exc}") from exc

    if wines.empty:
        raise ValueError(f"O arquivo de entrada está vazio: {input_path}")

    missing_columns = sorted(REQUIRED_COLUMNS - set(wines.columns))
    if missing_columns:
        raise ValueError(f"Colunas obrigatórias ausentes: {', '.join(missing_columns)}")

    rows_read = len(wines)
    print(f"Linhas lidas: {rows_read}")
    print("Nulos iniciais:")
    print(missing_values_report(wines).to_string())

    cleaned = clean_ratings(wines)
    rows_after_cleaning = len(cleaned)
    ratings_removed = rows_read - rows_after_cleaning
    print(f"Ratings removidos: {ratings_removed}")

    transformed = cleaned.copy()
    varieties = transformed["variety"].astype("string").str.strip()
    missing_varieties = varieties.isna() | varieties.eq("")
    varieties_filled = int(missing_varieties.sum())
    transformed["variety"] = varieties.mask(missing_varieties, "Unknown").astype(object)
    print(f"Variedades preenchidas com Unknown: {varieties_filled}")

    if transformed.empty:
        raise ValueError("Nenhum registro válido restou após a limpeza dos ratings.")
    if not pd.api.types.is_numeric_dtype(transformed["rating"]):
        raise ValueError("A coluna rating deve ser numérica após a limpeza.")
    if transformed["rating"].isna().any():
        raise ValueError("A coluna rating contém valores nulos após a limpeza.")
    if not np.isfinite(transformed["rating"].to_numpy(dtype=float)).all():
        raise ValueError("A coluna rating contém valores não finitos.")
    if transformed["variety"].isna().any() or transformed["variety"].astype("string").str.strip().eq("").any():
        raise ValueError("A coluna variety contém valores nulos ou em branco após o tratamento.")

    print("Nulos finais:")
    print(missing_values_report(transformed).to_string())

    stats = rating_stats_by_variety(transformed)
    if "variety" not in stats.columns:
        stats = stats.reset_index()
    summary = (
        stats[["variety", "count", "mean"]]
        .rename(columns={"count": "wine_count", "mean": "avg_rating"})
        .sort_values(["wine_count", "variety"], ascending=[False, True], kind="mergesort")
        .reset_index(drop=True)
    )

    if int(summary["wine_count"].sum()) != rows_after_cleaning:
        raise ValueError("A soma de wine_count não corresponde às linhas após a limpeza.")
    if not summary["variety"].is_unique:
        raise ValueError("O resumo contém variedades duplicadas.")
    if not np.isfinite(summary["avg_rating"].to_numpy(dtype=float)).all():
        raise ValueError("O resumo contém médias de rating não finitas.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "summary.csv"
    markdown_path = OUTPUT_DIR / "summary.md"
    markdown = _build_markdown(
        summary,
        rows_read,
        rows_after_cleaning,
        ratings_removed,
        varieties_filled,
    )
    try:
        summary.to_csv(csv_path, index=False, encoding="utf-8")
        markdown_path.write_text(markdown, encoding="utf-8", newline="\n")
    except OSError:
        for path in (csv_path, markdown_path):
            path.unlink(missing_ok=True)
        raise

    print(f"Resumo CSV: {csv_path}")
    print(f"Resumo Markdown: {markdown_path}")
    return csv_path, markdown_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Valida e resume o dataset local de vinhos.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Caminho do CSV de entrada.")
    args = parser.parse_args(argv)

    try:
        run_pipeline(args.input)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Erro no ETL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
