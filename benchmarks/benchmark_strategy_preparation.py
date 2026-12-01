"""Profile strategy preparation and stop at the facade's evolution boundary.

The default workload matches test_tmp2.py. Imports, optional cache/reference
serialization, and profile-file writing are excluded from total_seconds. Timers
are inclusive and nested, so their individual values must not be summed.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
from contextlib import contextmanager, ExitStack
import cProfile
from dataclasses import fields
from datetime import date
from functools import wraps
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import polars as pl
from sqlalchemy.engine import Engine
import torch

from ifera.strategy_optimization import _data, _features, _preparation
from ifera.strategy_optimization import optimizer
from ifera.strategy_optimization._data import MarketData, StrategyData
from ifera.strategy_optimization._evaluation import OptimizationMode
from ifera.strategy_optimization._preparation import PreparedStrategy

_MARKET_FIELDS = ("underlying", "options", "daily_history", "gex")
_SOURCE_FILES = (
    "_data.py",
    "_oracle_queries.py",
    "_daily_history.py",
    "_yahoo_history.py",
    "_preparation.py",
    "_features.py",
    "_feature_indicators.py",
    "_indicators.py",
    "_gex.py",
    "_events.py",
    "optimizer.py",
    "feature_templates.yaml",
    "default_features.yaml",
)


class _StopBeforeEvolution(Exception):
    """Terminate the facade before an evolutionary optimizer can be constructed."""


class Timings:
    """Collect inclusive stage durations, call counts, and fetched row counts."""

    def __init__(self, verbose: bool = False) -> None:
        self.stages: dict[str, dict[str, float | int]] = {}
        self.rows: dict[str, int] = {}
        self.verbose = verbose

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        """Accumulate even failed calls without altering their exception behavior."""
        visible = self.verbose and (
            name in ("load_market", "prepare_strategy", "events.load", "gex.features")
            or name.endswith(".total")
        )
        if visible:
            print(f"Starting {name}", file=sys.stderr, flush=True)
        started = perf_counter()
        try:
            yield
        finally:
            elapsed = perf_counter() - started
            record = self.stages.setdefault(name, {"seconds": 0.0, "calls": 0})
            record["seconds"] += elapsed
            record["calls"] += 1
            if visible:
                print(f"Finished {name}: {elapsed:.3f}s", file=sys.stderr, flush=True)

    def wrap(self, name: str, function: Callable[..., Any]) -> Callable[..., Any]:
        """Wrap a function without changing its arguments or result."""

        @wraps(function)
        def measured(*args: Any, **kwargs: Any) -> Any:
            with self.measure(name):
                return function(*args, **kwargs)

        return measured


class _TimedCursor:
    """Forward Oracle cursor calls while separating execute and fetch durations."""

    def __init__(self, cursor: Any, timings: Timings, name: str) -> None:
        self.cursor = cursor
        self.timings = timings
        self.name = name

    def execute(self, *args: Any, **kwargs: Any) -> Any:
        """Measure server execution, including any driver prefetch."""
        with self.timings.measure(f"{self.name}.execute"):
            return self.cursor.execute(*args, **kwargs)

    def fetchmany(self, *args: Any, **kwargs: Any) -> list[Any]:
        """Measure network fetches and count every returned row."""
        with self.timings.measure(f"{self.name}.fetch"):
            rows = self.cursor.fetchmany(*args, **kwargs)
        self.timings.rows[self.name] = self.timings.rows.get(self.name, 0) + len(rows)
        return rows


class _TimedConnection:
    """Forward the native connection and time owned-engine Arrow batch fetching."""

    def __init__(self, connection: Any, timings: Timings, name: str) -> None:
        self.connection = connection
        self.timings = timings
        self.name = name

    def __getattr__(self, name: str) -> Any:
        return getattr(self.connection, name)

    def fetch_df_batches(self, *args: Any, **kwargs: Any) -> Iterator[Any]:
        """Include first-batch prefetch in execution and release the native iterator."""
        batches = self.connection.fetch_df_batches(*args, **kwargs)
        first = True
        try:
            while True:
                try:
                    suffix = "execute" if first else "fetch"
                    with self.timings.measure(f"{self.name}.{suffix}"):
                        batch = next(batches)
                except StopIteration:
                    return
                first = False
                self.timings.rows[self.name] = (
                    self.timings.rows.get(self.name, 0) + batch.num_rows()
                )
                yield batch
        finally:
            close = getattr(batches, "close", None)
            if callable(close):
                close()


def save_market_cache(market: MarketData, directory: Path) -> None:
    """Save immutable benchmark inputs as compressed Arrow files, without pickle."""
    directory.mkdir(parents=True, exist_ok=True)
    present = []
    for name in _MARKET_FIELDS:
        frame = getattr(market, name)
        if frame is not None:
            frame.write_ipc(directory / f"{name}.arrow", compression="zstd")
            present.append(name)
    (directory / "market.json").write_text(
        json.dumps({"version": 1, "present": present}) + "\n", encoding="utf-8"
    )


def load_market_cache(directory: Path) -> MarketData:
    """Load only fixed cache filenames; never execute serialized Python objects."""
    metadata = json.loads((directory / "market.json").read_text(encoding="utf-8"))
    present = metadata.get("present")
    if (
        metadata.get("version") != 1
        or not isinstance(present, list)
        or not {"underlying", "options"} <= set(present)
        or not set(present) <= set(_MARKET_FIELDS)
    ):
        raise ValueError("Unsupported preprocessing market cache")
    values = {
        name: (pl.read_ipc(directory / f"{name}.arrow") if name in present else None)
        for name in _MARKET_FIELDS
    }
    return MarketData(
        cast(pl.DataFrame, values["underlying"]),
        cast(pl.DataFrame, values["options"]),
        values["daily_history"],
        values["gex"],
    )


class _CachedSource:
    """Return preloaded frames with the standard caller-owned source protocol."""

    def __init__(self, market: MarketData) -> None:
        self.market = market

    def load(self, data: StrategyData, lookback_days: int = 400) -> MarketData:
        """Reuse exactly the supplied data; lookback coverage is caller-owned."""
        del lookback_days
        identities = self.market.options.select(
            "trade_index", pl.col("datetime").dt.date().alias("date")
        ).unique()
        if (
            identities["trade_index"].n_unique() != identities.height
            or identities["date"].n_unique() != identities.height
        ):
            raise ValueError("Cached quotes must identify exactly one trade per date")
        selected = data.trades.select(
            pl.col("trade_index").alias("__selected_index"),
            pl.col("opened").dt.date().alias("date"),
        )
        mapping = identities.join(selected, on="date", how="inner", validate="1:1")
        if mapping.height != data.trades.height:
            raise ValueError("Market cache does not cover every selected trade date")
        options = (
            self.market.options.join(
                mapping.select("trade_index", "__selected_index"),
                on="trade_index",
                how="inner",
                validate="m:1",
                maintain_order="left",
            )
            .with_columns(pl.col("__selected_index").alias("trade_index"))
            .drop("__selected_index")
        )
        keys = ["trade_index", "direction", "right", "strike"]
        if (
            not options.select(keys)
            .unique()
            .sort(keys)
            .equals(data.legs.select(keys).unique().sort(keys))
        ):
            raise ValueError(
                "Cached option contracts differ from the selected strategy"
            )
        return MarketData(
            self.market.underlying, options, self.market.daily_history, self.market.gex
        )


def _tensor_arrays(prepared: PreparedStrategy) -> dict[str, np.ndarray]:
    """Expose CPU copies of every tensor, including categorical masks and mappings."""
    return {
        field.name: value.detach().cpu().numpy()
        for field in fields(prepared.tensors)
        if isinstance(value := getattr(prepared.tensors, field.name), torch.Tensor)
    }


def save_reference(prepared: PreparedStrategy, directory: Path) -> None:
    """Persist reference tensors and exit accounting without pickle."""
    directory.mkdir(parents=True, exist_ok=True)
    save_arrays = cast(Callable[..., None], np.savez)
    save_arrays(
        directory / "tensors.npz", allow_pickle=False, **_tensor_arrays(prepared)
    )
    prepared.exits.write_ipc(directory / "exits.arrow", compression="zstd")
    (directory / "prepared.json").write_text(
        json.dumps(
            {
                "features": [feature.name for feature in prepared.features],
                "dates": [day.isoformat() for day in prepared.data.dates],
            }
        )
        + "\n",
        encoding="utf-8",
    )


def compare_reference(prepared: PreparedStrategy, directory: Path) -> dict[str, Any]:
    """Require matching observations/accounting and report exact tensor equality."""
    metadata = json.loads((directory / "prepared.json").read_text(encoding="utf-8"))
    expected_metadata = {
        "features": [feature.name for feature in prepared.features],
        "dates": [day.isoformat() for day in prepared.data.dates],
    }
    if metadata != expected_metadata:
        raise AssertionError("Reference feature order or market calendar differs")
    details = {}
    with np.load(directory / "tensors.npz", allow_pickle=False) as reference:
        actual = _tensor_arrays(prepared)
        if set(reference.files) != set(actual):
            raise AssertionError("Reference tensor fields differ")
        for name, values in actual.items():
            expected = reference[name]
            if values.dtype != expected.dtype:
                raise AssertionError(f"Reference tensor dtype differs for {name}")
            if np.issubdtype(values.dtype, np.inexact):
                np.testing.assert_allclose(
                    values, expected, rtol=1e-6, atol=1e-7, equal_nan=True
                )
            else:
                np.testing.assert_array_equal(values, expected)
            details[name] = {
                "exact": bool(np.array_equal(values, expected, equal_nan=True)),
                "shape": list(values.shape),
            }
    reference_exits = pl.read_ipc(directory / "exits.arrow")
    if not prepared.exits.select(reference_exits.columns).equals(reference_exits):
        raise AssertionError("Reference exit accounting differs")
    return {"tensors": details, "exit_accounting_equal": True}


def _instrument(stack: ExitStack, timings: Timings) -> None:
    """Install observational wrappers around both facade and preparation stages."""
    targets = (
        (optimizer, "load_features", "load_features"),
        (optimizer, "load_strategy", "load_strategy"),
        (optimizer, "select_strategy_dates", "select_strategy_dates"),
        (optimizer, "_load_market", "load_market"),
        (_data, "complete_daily_history", "daily_history.complete"),
        (_preparation, "load_event_dates", "events.load"),
        (_preparation, "event_flags", "events.flags"),
        (_preparation, "gex_features", "gex.features"),
        (_preparation, "_underlying_history", "underlying.history"),
        (_preparation, "_trade_observations", "trades.observations"),
        (_preparation, "_combination_quotes", "trades.combinations"),
        (_preparation, "build_features", "features.build"),
    )
    if hasattr(_preparation, "_prepare_combination_quotes"):
        targets += (
            (
                _preparation,
                "_prepare_combination_quotes",
                "trades.combinations.bulk",
            ),
        )
    for module, attribute, name in targets:
        stack.enter_context(
            patch.object(
                module, attribute, timings.wrap(name, getattr(module, attribute))
            )
        )
    stack.enter_context(
        patch.object(Engine, "connect", timings.wrap("oracle.connect", Engine.connect))
    )
    original_fetch = getattr(_data, "_fetch_frame")

    def fetch(
        connection: Any,
        cursor: Any,
        query: str,
        requests: str,
        schema: pl.Schema,
        **kwargs: Any,
    ):
        label = (
            "gex"
            if "call_gex" in schema
            else "options" if "trade_index" in schema else "underlying"
        )
        name = f"oracle.{label}"
        with timings.measure(f"{name}.total"):
            if kwargs.get("use_arrow") and callable(
                getattr(connection, "fetch_df_batches", None)
            ):
                connection = _TimedConnection(connection, timings, name)
            return original_fetch(
                connection,
                _TimedCursor(cursor, timings, name),
                query,
                requests,
                schema,
                **kwargs,
            )

    stack.enter_context(patch.object(_data, "_fetch_frame", fetch))
    original_indicator = _features.indicator_feature

    def indicator(
        observations: pl.DataFrame, history: pl.DataFrame, spec: Any, **kwargs: Any
    ):
        with timings.measure(f"features.indicator.{spec.template}"):
            return original_indicator(observations, history, spec, **kwargs)

    stack.enter_context(patch.object(_features, "indicator_feature", indicator))


def _run_facade(*args: Any, **kwargs: Any) -> None:
    """Require the actual facade to stop at the intercepted evolution boundary."""
    try:
        optimizer.optimize_strategy_from_csv(*args, **kwargs)
    except _StopBeforeEvolution:
        return
    raise AssertionError("Facade returned without reaching the evolution boundary")


def run_benchmark(
    *,
    portfolio: str = "pf_005_exp",
    strategy: str = "AftPC2_raw",
    mode: str = "combined",
    start_date: date | None = date(2023, 1, 1),
    end_date: date | None = None,
    lookback_days: int = 400,
    exit_slippage: float = 0.05,
    features_file: Path | None = None,
    device: str | None = None,
    stage: str = "full",
    label: str = "baseline",
    market_cache: Path | None = None,
    save_market: Path | None = None,
    write_reference: Path | None = None,
    reference: Path | None = None,
    profile: Path | None = None,
    verbose: bool = False,
    market_data_source: optimizer.MarketDataSource | None = None,
) -> dict[str, Any]:
    """Measure the requested preparation path and forbid all evolutionary work."""
    if stage not in ("full", "prepare"):
        raise ValueError("stage must be full or prepare")
    if market_cache is not None and market_data_source is not None:
        raise ValueError("Choose a cache or caller-owned source, not both")
    source = (
        _CachedSource(load_market_cache(market_cache))
        if market_cache is not None
        else market_data_source
    )
    if stage == "prepare" and source is None:
        raise ValueError("prepare stage requires --market-cache or a data source")
    timings = Timings(verbose)
    captured: dict[str, Any] = {}
    original_prepare = _preparation.prepare_strategy
    original_load = getattr(optimizer, "_load_market")

    def load(*args: Any, **kwargs: Any) -> MarketData:
        captured["market"] = original_load(*args, **kwargs)
        return captured["market"]

    def prepare(*args: Any, **kwargs: Any) -> PreparedStrategy:
        with timings.measure("prepare_strategy"):
            captured["prepared"] = original_prepare(*args, **kwargs)
        return captured["prepared"]

    def stop(*_args: Any, **_kwargs: Any) -> None:
        raise _StopBeforeEvolution

    profiler = cProfile.Profile() if profile is not None else None
    with ExitStack() as stack:
        stack.enter_context(patch.object(optimizer, "_load_market", load))
        stack.enter_context(patch.object(optimizer, "prepare_strategy", prepare))
        stack.enter_context(patch.object(optimizer, "_evolve", stop))
        _instrument(stack, timings)
        started = perf_counter()
        if profiler is not None:
            profiler.enable()
        try:
            if stage == "full":
                _run_facade(
                    portfolio,
                    strategy,
                    mode=mode,
                    start_date=start_date,
                    end_date=end_date,
                    lookback_days=lookback_days,
                    exit_slippage=exit_slippage,
                    features_file=features_file,
                    optimizer_parameters={"device": device} if device else None,
                    market_data_source=source,
                    show_progress=False,
                    show_plot=False,
                    print_report=False,
                )
            else:
                selected_mode = OptimizationMode(mode)
                features = tuple(
                    feature
                    for feature in optimizer.load_features(features_file)
                    if selected_mode == OptimizationMode.COMBINED
                    or feature.category
                    in (
                        "any",
                        (
                            "entry"
                            if selected_mode == OptimizationMode.ENTRY_FILTER
                            else "exit"
                        ),
                    )
                )
                data = optimizer.select_strategy_dates(
                    optimizer.load_strategy(portfolio, strategy), start_date, end_date
                )
                captured["market"] = cast(optimizer.MarketDataSource, source).load(
                    data, lookback_days=lookback_days
                )
                prepare(
                    data,
                    captured["market"],
                    features,
                    selected_mode,
                    exit_slippage,
                    feature_device=device,
                )
        finally:
            elapsed = perf_counter() - started
            if profiler is not None:
                profiler.disable()
    prepared = captured["prepared"]
    market = captured["market"]
    if save_market is not None:
        save_market_cache(market, save_market)
    if write_reference is not None:
        save_reference(prepared, write_reference)
    comparison = (
        compare_reference(prepared, reference) if reference is not None else None
    )
    if profile is not None and profiler is not None:
        profile.parent.mkdir(parents=True, exist_ok=True)
        profiler.dump_stats(profile)
    source_directory = Path(_data.__file__).parent
    return {
        "label": label,
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "polars": pl.__version__,
            "torch": torch.__version__,
            "oracledb": _data.oracledb.__version__,
            "polars_threads": pl.thread_pool_size(),
        },
        "stage": stage,
        "total_seconds": elapsed,
        "timings_are_inclusive": True,
        "evolution_started": False,
        "boundary": "_evolve entry before EA construction and final tensor transfer",
        "portfolio": portfolio,
        "strategy": strategy,
        "mode": mode,
        "start_date": prepared.data.dates[0].isoformat(),
        "end_date": prepared.data.dates[-1].isoformat(),
        "lookback_days": lookback_days,
        "features": len(prepared.features),
        "trades": prepared.data.trades.height,
        "observations": prepared.tensors.entry_features.shape[0]
        + prepared.tensors.exit_features.shape[0],
        "market_rows": {
            name: frame.height if (frame := getattr(market, name)) is not None else None
            for name in _MARKET_FIELDS
        },
        "stages": timings.stages,
        "query_rows": timings.rows,
        "market_cache": str(market_cache) if market_cache is not None else None,
        "comparison": comparison,
        "source_sha256": {
            name: hashlib.sha256((source_directory / name).read_bytes()).hexdigest()
            for name in _SOURCE_FILES
        },
    }


def main() -> None:
    """Append one measurement to a JSON log without running evolution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portfolio", default="pf_005_exp")
    parser.add_argument("--strategy", default="AftPC2_raw")
    parser.add_argument(
        "--mode", choices=[mode.value for mode in OptimizationMode], default="combined"
    )
    parser.add_argument(
        "--start-date", type=date.fromisoformat, default=date(2023, 1, 1)
    )
    parser.add_argument("--end-date", type=date.fromisoformat)
    parser.add_argument("--lookback-days", type=int, default=400)
    parser.add_argument("--exit-slippage", type=float, default=0.05)
    parser.add_argument("--features-file", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--stage", choices=("full", "prepare"), default="full")
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--market-cache", type=Path)
    parser.add_argument("--save-market", type=Path)
    parser.add_argument("--write-reference", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--verbose", action="store_true")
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
