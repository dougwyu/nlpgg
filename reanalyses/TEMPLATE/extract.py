"""Rebuild reanalyses/KEY/data/ from the original source.

Usage (from the repository root):
    python reanalyses/KEY/extract.py                  # data downloaded from a deposit
    python reanalyses/KEY/extract.py PATH/TO/paper.pdf  # data read from the PDF's figures

Record in each CSV's `source` column the paper, figure or table, and how the
values were obtained. Never commit the PDF itself.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def main(argv: list[str]) -> None:
    DATA.mkdir(exist_ok=True)
    raise NotImplementedError("read the source and write CSVs to data/")


if __name__ == "__main__":
    main(sys.argv[1:])
