# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Measure prompt photon response, direct source, and attribution on ACE data.

Example:
    python benchmarks/benchmark_photon_source.py /path/to/xsdir 92235.00c
"""

import argparse
import resource
import statistics
import time

import numpy as np

from aleathor.nucdata import NucMaterial, Nuclide, XsDir
from aleathor.experimental.spectra import NeutronSpectrum


def measure(label, operation, repeats):
    timings = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = operation()
        timings.append(time.perf_counter() - started)
    print(f"{label:24s} median={statistics.median(timings):.6f}s "
          f"min={min(timings):.6f}s")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xsdir")
    parser.add_argument("zaid")
    parser.add_argument("--points", type=int, default=64)
    parser.add_argument("--bins", type=int, default=64)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.points, args.bins, args.samples, args.repeats) <= 0:
        parser.error("points, bins, samples, and repeats must be positive")
    if args.points < 2:
        parser.error("points must be at least two")

    material = NucMaterial().add(Nuclide(XsDir(args.xsdir), args.zaid), 0.01)
    energies = np.linspace(0.5, 4.0, args.points)
    edges = np.linspace(0.0, 5.0, args.bins + 1)
    spectrum = NeutronSpectrum.pointwise(energies, np.ones(args.points))

    legacy = measure("response Monte Carlo", lambda: material.photon_response(
        energies, edges, samples_per_channel=args.samples,
        method="monte_carlo"), args.repeats)
    hybrid = measure("response hybrid", lambda: material.photon_response(
        energies, edges, samples_per_channel=args.samples,
        method="hybrid"), args.repeats)
    source = measure("chunked source hybrid", lambda: material.photon_source(
        spectrum, edges, samples_per_channel=args.samples), args.repeats)
    def cold_attribution():
        source.clear_attribution_cache()
        return source.contributors(
            group_by=("isotope", "reaction", "neutron_interval"))

    report = measure("joint attribution cold", cold_attribution, args.repeats)
    measure("joint attribution warm", lambda: source.contributors(
        group_by=("isotope", "reaction", "neutron_interval")), args.repeats)

    folded = hybrid.fold(spectrum.values)
    print(f"source={source.total_rate_density:.12g} "
          f"folded={folded.total_rate_density:.12g} "
          f"attributed={report.total:.12g}")
    print(f"max source/fold difference={np.max(np.abs(source.rates - folded.rates)):.3e}")
    print(f"coverage={source.coverage_status} "
          f"outside_range={source.outside_range_rate_density:.12g} "
          f"aggregate_gap={source.aggregate_gap_rate_density}")
    print(f"legacy/hybrid response sum={legacy.values.sum():.12g}/"
          f"{hybrid.values.sum():.12g}")
    print(f"peak process RSS={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss} KiB")


if __name__ == "__main__":
    main()
