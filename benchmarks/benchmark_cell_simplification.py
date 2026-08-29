#!/usr/bin/env python3
"""Deterministic proof-assisted cell simplification microbenchmarks."""

import argparse
import time

import aleathor as ath


def cases():
    nested = ath.Model()
    terms = [ath.Sphere(0, 0, 0, radius=r).interior()
             for r in range(2, 18)]
    region = terms[0]
    for term in terms[1:]:
        region &= term
    yield "large_intersection", nested.add_cell(region, cell_id=1)

    covered = ath.Model()
    small = ath.Sphere(0, 0, 0, radius=2)
    large = ath.Sphere(0, 0, 0, radius=5)
    left = -large & -ath.XPlane(1)
    right = -large & +ath.XPlane(-1)
    yield "combined_union_cover", covered.add_cell(
        (-small) | left | right, cell_id=2)

    coincident = ath.Model()
    a = ath.Sphere(0, 0, 0, radius=2)
    b = ath.Sphere(0, 0, 0, radius=2)
    yield "inconclusive_boundary", coincident.add_cell(-a & -b, cell_id=3)


def batch_case(count=32):
    model = ath.Model()
    for index in range(count):
        x = float(index * 12)
        small = ath.Sphere(x, 0, 0, radius=2)
        large = ath.Sphere(x, 0, 0, radius=5)
        model.add_cell(-small & -large, cell_id=1000 + index,
                       universe=index % 4)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    args = parser.parse_args()
    print("case,workers,best_seconds,proof_nodes,changed,complete")
    for name, cell in cases():
        for workers in args.workers:
            best = float("inf")
            receipt = None
            for _ in range(args.repeats):
                start = time.perf_counter()
                receipt = cell.simplify(
                    workers=workers,
                    max_depth=8 if name != "inconclusive_boundary" else 5,
                )
                best = min(best, time.perf_counter() - start)
            print(f"{name},{workers},{best:.9f},"
                  f"{receipt.stats['proof_nodes']},"
                  f"{int(receipt.changed)},{int(receipt.complete)}")
    model = batch_case()
    for workers in args.workers:
        best = float("inf")
        receipt = None
        for _ in range(args.repeats):
            start = time.perf_counter()
            receipt = model.repair.simplify(
                "octree_proof", workers=workers, max_depth=8)
            best = min(best, time.perf_counter() - start)
        proof_nodes = sum(item.stats["proof_nodes"] for item in receipt.cells)
        print(f"model_batch_32,{workers},{best:.9f},{proof_nodes},"
              f"{int(receipt.changed)},{int(receipt.complete)}")


if __name__ == "__main__":
    main()
