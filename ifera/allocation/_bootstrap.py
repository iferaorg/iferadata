"""Bootstrap whole portfolio sessions, optionally preserving consecutive days."""

from __future__ import annotations

import operator
from collections.abc import Callable, Sequence
from datetime import date
from functools import partial

import torch

BootstrapSampler = Callable[[int, int, int, torch.device, int | None], torch.Tensor]

# Limit transient tensors independently of the number of candidates or paths.
_CHUNK_ELEMENTS = 262_144


def resolve_block_size(method: str, block_size: int | None) -> int:
    """Resolve calendar weeks or the expected length in sessions for stationary paths."""
    if not isinstance(method, str):
        raise TypeError("bootstrap_method must be a string")
    if method not in ("iid", "calendar_week", "stationary"):
        raise ValueError(
            "bootstrap_method must be 'iid', 'calendar_week' or 'stationary'"
        )
    if block_size is None:
        return 5 if method == "stationary" else 1
    if isinstance(block_size, bool):
        raise TypeError("bootstrap_block_size must be an integer")
    try:
        size = operator.index(block_size)
    except TypeError as exc:
        raise TypeError("bootstrap_block_size must be an integer") from exc
    if size <= 0:
        raise ValueError("bootstrap_block_size must be positive")
    if method == "iid" and size != 1:
        raise ValueError("bootstrap_block_size must be 1 or None for 'iid'")
    return size


def make_bootstrap_sampler(
    method: str,
    block_size: int | None,
    dates: Sequence[date] | None,
    time_count: int,
    iid_sampler: BootstrapSampler,
) -> BootstrapSampler:
    """Bind one training calendar without drawing any paths before memory checks."""
    size = resolve_block_size(method, block_size)
    if method == "iid" or (method == "stationary" and size == 1):
        return iid_sampler
    starts = None
    if method == "calendar_week":
        if dates is None or len(dates) != time_count:
            raise ValueError("calendar_week requires one bootstrap_dates entry per row")
        starts = _week_starts(dates)
    return partial(_sample_blocks, block_size=size, week_starts=starts)


def _week_starts(dates: Sequence[date]) -> list[int]:
    """Locate each Monday-anchored week's first available session, even after holidays."""
    starts: list[int] = []
    previous = 0
    for index, session in enumerate(dates):
        if not isinstance(session, date):
            raise TypeError("bootstrap_dates must contain dates")
        ordinal = session.toordinal()
        if ordinal <= previous:
            raise ValueError("bootstrap_dates must be strictly increasing")
        # Ordinal 1 is a Monday. This also handles weeks spanning two years.
        if (ordinal - 1) // 7 != (previous - 1) // 7:
            starts.append(index)
        previous = ordinal
    return starts


def _sample_blocks(
    time_count: int,
    bootstrap_runs: int,
    bootstrap_length: int,
    device: torch.device,
    bootstrap_seed: int | None,
    *,
    block_size: int,
    week_starts: list[int] | None,
) -> torch.Tensor:
    """Generate one shared index matrix in reproducible, bounded batches of paths."""
    generator = (
        None
        if bootstrap_seed is None
        else torch.Generator(device=device).manual_seed(bootstrap_seed)
    )
    indices = torch.empty(
        (bootstrap_runs, bootstrap_length), dtype=torch.int64, device=device
    )
    offsets = torch.arange(bootstrap_length, device=device)
    chunk_runs = max(1, _CHUNK_ELEMENTS // bootstrap_length)
    if week_starts is None:
        for chunk in indices.split(chunk_runs):
            _stationary_indices(chunk, offsets, time_count, block_size, generator)
    else:
        # Start at any observed week. Multi-week blocks wrap within this fold.
        count = len(week_starts)
        lengths = [
            min(
                bootstrap_length,
                ((i + block_size) // count) * time_count
                + week_starts[(i + block_size) % count]
                - start,
            )
            for i, start in enumerate(week_starts)
        ]
        max_blocks = (bootstrap_length + min(lengths) - 1) // min(lengths)
        starts = torch.tensor(week_starts, device=device)
        spans = torch.tensor(lengths, device=device)
        for chunk in indices.split(chunk_runs):
            _calendar_indices(
                chunk, offsets, time_count, starts, spans, max_blocks, generator
            )
    return indices


def _stationary_indices(
    output: torch.Tensor,
    offsets: torch.Tensor,
    time_count: int,
    block_size: int,
    generator: torch.Generator | None,
) -> None:
    """Start uniformly, then restart independently with probability 1 / block_size."""
    starts = torch.randint(
        time_count, output.shape, device=output.device, generator=generator
    )
    restart = torch.rand(output.shape, device=output.device, generator=generator)
    # Position zero always begins a block, even when its random draw is large.
    last_start = torch.where(restart < 1.0 / block_size, offsets, 0).cummax(1).values
    torch.gather(starts, 1, last_start, out=output)
    output.add_(offsets).sub_(last_start).remainder_(time_count)


def _calendar_indices(
    output: torch.Tensor,
    offsets: torch.Tensor,
    time_count: int,
    starts: torch.Tensor,
    spans: torch.Tensor,
    max_blocks: int,
    generator: torch.Generator | None,
) -> None:
    """Join variable-length week blocks and truncate only the final block."""
    choices = torch.randint(
        len(starts),
        (len(output), max_blocks),
        device=output.device,
        generator=generator,
    )
    lengths = spans[choices]
    ends = lengths.cumsum(dim=1)
    # Map each output session to its block, then translate it to a source row.
    block = torch.searchsorted(ends, offsets.expand_as(output).contiguous(), right=True)
    shifts = starts[choices] - (ends - lengths)
    torch.gather(shifts, 1, block, out=output)
    output.add_(offsets).remainder_(time_count)
