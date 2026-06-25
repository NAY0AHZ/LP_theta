from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

from reconstruct import (
    parse_angle_set,
    ReconstructionSettings,
    random_reconstruction,
    exhaustive_reconstruction,
    results_to_rows,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xiA", nargs=4, type=float, required=True)
    parser.add_argument("--xiD", nargs=4, type=float, required=True)
    parser.add_argument("--nplies", type=int, default=16)
    parser.add_argument("--angles", default="0,45,-45,90")
    parser.add_argument("--method", choices=["random", "exhaustive"], default="random")
    parser.add_argument("--samples", type=int, default=50000)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("--not-symmetric", action="store_true")
    parser.add_argument("--max-consecutive", type=int, default=4)
    parser.add_argument("--output", default="reconstruction_results.csv")
    args = parser.parse_args()

    settings = ReconstructionSettings(
        nplies=args.nplies,
        angle_set=parse_angle_set(args.angles),
        target_xiA=np.array(args.xiA, dtype=float),
        target_xiD=np.array(args.xiD, dtype=float),
        weight_xiA=np.ones(4),
        weight_xiD=np.ones(4),
        symmetric=not args.not_symmetric,
        balanced=args.balanced,
        max_consecutive=args.max_consecutive,
        top_k=args.top_k,
        random_samples=args.samples,
        seed=args.seed,
    )

    results = random_reconstruction(settings) if args.method == "random" else exhaustive_reconstruction(settings)
    df = pd.DataFrame(results_to_rows(results))
    df.to_csv(args.output, index=False)
    print(df.head(min(args.top_k, 10)).to_string(index=False))
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
