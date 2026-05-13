from __future__ import annotations

import argparse

from mlp_eurosat.report import build_pdf_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a simple PDF report from exported experiment artifacts.")
    parser.add_argument("--train-dir", default="outputs/train_default")
    parser.add_argument("--eval-dir", default="outputs/eval_default")
    parser.add_argument("--output-pdf", default="outputs/report/eurosat_mlp_report.pdf")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = build_pdf_report(
        train_dir=args.train_dir,
        eval_dir=args.eval_dir,
        output_pdf=args.output_pdf,
    )
    print(f"report_pdf={output.resolve()}")


if __name__ == "__main__":
    main()
