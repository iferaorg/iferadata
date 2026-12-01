"""Measure complete GEX feature preparation, including all CUDA transfers.

Run ``python -m benchmarks.benchmark_gex --device cpu`` and repeat with CUDA.
Fixture construction is excluded; grouping, sorting, shared prefixes, basket
selection, derived metrics, and returning the final Polars frame are included.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time
from typing import Any

import numpy as np
import polars as pl
import torch

from ifera.strategy_optimization._features import FeatureSpec
from ifera.strategy_optimization._gex import gex_features


def make_fixture(
    minutes: int, strikes: int
) -> tuple[pl.DataFrame, pl.DataFrame, tuple[FeatureSpec, ...]]:
    """Build deterministic minute chains and ten features sharing three baskets."""
    if minutes < 1 or strikes < 1:
        raise ValueError("minutes and strikes must be positive")
    instants = (
        np.datetime64("2026-11-13T09:30", "us")
        + np.arange(minutes).astype("timedelta64[m]")
    ).astype("datetime64[us]")
    offset = np.linspace(-1.0, 1.0, strikes)
    spots = 5000.0 + np.sin(np.arange(minutes) * 0.013) * 20.0
    scale = np.repeat(1.0 + np.sin(np.arange(minutes) * 0.01) * 0.1, strikes)
    distance = np.tile(offset, minutes)
    gex = pl.DataFrame(
        {
            "symbol": ["SPX"] * (minutes * strikes),
            "datetime": np.repeat(instants, strikes),
            "strike": np.tile(
                5000.0 + np.arange(strikes) * 5.0 - (strikes - 1) * 2.5, minutes
            ),
            "call_gex": 1e9
            * (1.0 + distance * 0.2)
            * np.exp(-(distance**2) * 3.0)
            * scale,
            "put_gex": -1e9
            * (1.0 - distance * 0.15)
            * np.exp(-(distance**2) * 2.0)
            * scale,
        }
    )
    observations = pl.DataFrame(
        {"symbol": ["SPX"] * minutes, "datetime": instants, "underlying_price": spots}
    )
    features = []
    for name in ("call_gex", "put_gex", "net_gex", "total_abs_gex", "gex_ratio"):
        features.append(
            FeatureSpec(
                name,
                "continuous",
                "any",
                name,
                parameters={"strikes": 50, "selection": "near"},
            )
        )
        comparison = f"{name}_comparison"
        features.append(
            FeatureSpec(
                comparison,
                "bool",
                "any",
                comparison,
                parameters={
                    "strikes1": 50,
                    "selection1": "above",
                    "strikes2": 50,
                    "selection2": "below",
                },
            )
        )
    return gex, observations, tuple(features)


def run_benchmark(
    *,
    minutes: int = 3900,
    strikes: int = 101,
    device: str = "cpu",
    repeats: int = 5,
    warmups: int = 1,
    label: str = "baseline",
) -> dict[str, Any]:
    """Report synchronized end-to-end milliseconds and an output checksum."""
    if repeats < 1 or warmups < 0:
        raise ValueError("repeats must be positive and warmups nonnegative")
    resident_device = torch.device(device)
    if resident_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this execution environment")
    gex, observations, features = make_fixture(minutes, strikes)

    def measured():
        if resident_device.type == "cuda":
            torch.cuda.synchronize(resident_device)
        started = time.perf_counter()
        result = gex_features(gex, observations, features, device=resident_device)
        if resident_device.type == "cuda":
            torch.cuda.synchronize(resident_device)
        return (time.perf_counter() - started) * 1000.0, result

    cold, result = measured()
    for _ in range(warmups):
        measured()
    samples = []
    for _ in range(repeats):
        elapsed, result = measured()
        samples.append(elapsed)
    implementation = (
        Path(__file__).resolve().parents[1] / "ifera/strategy_optimization/_gex.py"
    )
    return {
        "label": label,
        "device": str(resident_device),
        "gpu": (
            torch.cuda.get_device_name(resident_device)
            if resident_device.type == "cuda"
            else None
        ),
        "torch": torch.__version__,
        "minutes": minutes,
        "strikes": strikes,
        "gex_rows": gex.height,
        "features": len(features),
        "warmups": warmups,
        "repeats": repeats,
        "cold_ms": cold,
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "samples_ms": samples,
        "checksum": float(
            np.nansum(result.select(pl.exclude("symbol", "datetime")).to_numpy())
        ),
        "source_sha256": hashlib.sha256(implementation.read_bytes()).hexdigest(),
    }


def main() -> None:
    """Print one JSON record and optionally append it to an experiment file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--minutes", type=int, default=3900)
    parser.add_argument("--strikes", type=int, default=101)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--output", type=Path)
    arguments = vars(parser.parse_args())
    output = arguments.pop("output")
    result = run_benchmark(**arguments)
    print(json.dumps(result, indent=2))
    if output is not None:
        records = (
            json.loads(output.read_text(encoding="utf-8")) if output.exists() else []
        )
        records.append(result)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
