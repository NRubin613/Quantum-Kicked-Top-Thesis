#!/usr/bin/env python3
"""Regenerate the Chapter 4 thesis figures from the cleaned codebase."""

from __future__ import annotations

from pathlib import Path
import argparse
import sys

from pt_kicked_top import KickedTopParams

# Reuse the public CLI plotting function so there is only one implementation.
from make_density_comparison import make_comparison


FIGDIR = Path(__file__).resolve().parents[1] / "figures"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick-test",
        action="store_true",
        help="Use tiny L/grid values to test that the script runs quickly.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.quick_test:
        cases = [
            (
                KickedTopParams(p=2.0, gamma=0.1, k=0.5, L=6, tf=2, ngrid=18),
                FIGDIR / "test_mixed_quick.png",
            ),
            (
                KickedTopParams(p=2.0, gamma=0.1, k=1.0, L=6, tf=2, ngrid=18),
                FIGDIR / "test_chaotic_quick.png",
            ),
        ]
    else:
        cases = [
            (
                KickedTopParams(p=2.0, gamma=0.3, k=0.5, L=40, tf=11, ngrid=144),
                FIGDIR / "fig1_mixed_adjoint_fine_t11.png",
            ),
            (
                KickedTopParams(p=2.0, gamma=0.5, k=7.0, L=40, tf=2, ngrid=144),
                FIGDIR / "fig2_chaotic_adjoint_fine_t2.png",
            ),
        ]

    for params, output in cases:
        print(f"Generating {output.name}")
        make_comparison(params, output)

    print("Done.")


if __name__ == "__main__":
    main()
