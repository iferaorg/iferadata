"""Search stop-loss and profit-target levels for one strike selection."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable
from dataclasses import dataclass, field
import math

import torch
from torch import Tensor

from ifera.algorithms.evolutionary_dnf import _cpu_available_memory, _is_memory_error

EXPIRED = 0
STOP_LOSS = 1
PROFIT_TARGET = 2


@dataclass(frozen=True)
class StrikePaths:
    """Aligned accepted trades, with positive-oriented prices in option points.

    Minute columns run chronologically from after entry until before expiration.
    A missing mark is NaN and cannot trigger an exit. Entry prices include
    entry slippage and risk is the maximum loss at expiration. The day index
    locates each accepted trade in the full market calendar. Fees are dollars
    for all legs on one side of the trade.
    """

    minute_marks: Tensor
    entry_price: Tensor
    risk: Tensor
    expiration_price: Tensor
    trade_days: Tensor
    market_days: int
    credit: bool
    fees_per_side: float = 0.0


@dataclass(frozen=True)
class _ExitBatch:
    """Batched returns and execution accounting in accepted-trade order."""

    daily_ror: Tensor
    ror: Tensor
    profit: Tensor
    exit_price: Tensor
    exit_indices: Tensor
    exit_reason: Tensor


@dataclass(frozen=True)
class ExitGridWinner(_ExitBatch):
    """All top exit indices and one-dimensional outcomes for the first tie."""

    stop_loss: float | None
    profit_target: float | None
    objective_value: float
    evaluated: int
    tied_indices: Tensor


@dataclass
class _ExitLeaders:
    """Accumulate only the batches tied with the highest score so far."""

    score: float = -math.inf
    evaluated: int = 0
    batches: list[Tensor] = field(default_factory=list)

    def update(self, batch: tuple[float, Tensor | None, int] | None) -> None:
        """Record the scored count and update the tied indices when applicable."""
        if batch is None:
            return
        score, tied, count = batch
        self.evaluated += count
        if tied is not None:
            if score > self.score:
                self.batches.clear()
                self.score = score
            self.batches.append(tied)


@dataclass(frozen=True)
class _FirstHits:
    """Preread threshold outcomes or search them lazily if too large to cache."""

    levels: Tensor
    entry: Tensor
    mark_sign: int
    minute_count: int
    table: Tensor | None = None
    history: Tensor | None = None

    def find(self, indices: Tensor) -> Tensor:
        """Return one first-hit column per trade for each requested level."""
        if self.table is not None:
            return self.table[indices]
        if self.history is None:
            return indices.new_full(
                (indices.numel(), self.entry.numel()), self.minute_count
            )
        return _find_hits(
            self.history, self.entry, self.levels[indices], self.mark_sign
        )


def _available_memory(device: torch.device) -> int:
    """Include reusable allocator cache in the CUDA workspace estimate."""
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        return (
            free
            + torch.cuda.memory_reserved(device)
            - torch.cuda.memory_allocated(device)
        )
    return _cpu_available_memory()


def _find_hits(
    history: Tensor, entry: Tensor, levels: Tensor, mark_sign: int
) -> Tensor:
    """Locate the first inclusive crossing of each signed mark target."""
    targets = (entry[:, None] * levels * mark_sign).masked_fill_(
        levels.isinf(), torch.inf
    )
    return torch.searchsorted(history, targets, out_int32=True).transpose(0, 1)


def _first_hits(
    paths: StrikePaths,
    levels: tuple[float | None, ...],
    *,
    stop: bool,
    cache_bytes: int,
) -> _FirstHits:
    """Build monotonic mark histories with no minute-by-threshold workspace."""
    marks = paths.minute_marks
    count = marks.shape[1]
    side = -1 if paths.credit else 1
    mark_sign = -side if stop else side
    factors = paths.entry_price.new_tensor(
        [torch.inf if level is None else 1.0 + side * level / 100.0 for level in levels]
    )
    if count == 0 or all(level is None for level in levels):
        return _FirstHits(factors, paths.entry_price, mark_sign, count)

    oriented = marks * mark_sign
    oriented.masked_fill_(~oriented.isfinite(), -torch.inf)
    history = oriented.cummax(dim=1).values
    # Allow for target, index, and contiguous-table storage during construction.
    per_cell = paths.entry_price.element_size() + 8
    if len(levels) * len(marks) * per_cell <= cache_bytes:
        table = _find_hits(history, paths.entry_price, factors, mark_sign).contiguous()
        return _FirstHits(factors, paths.entry_price, mark_sign, count, table=table)
    return _FirstHits(factors, paths.entry_price, mark_sign, count, history=history)


def _exit_batch(
    paths: StrikePaths,
    stops: _FirstHits,
    targets: _FirstHits,
    indices: Tensor,
    stop_slippage: float,
    target_slippage: float | None,
) -> _ExitBatch:
    """Execute the earliest trigger, using limit fills when target slippage is None."""
    target_count = targets.levels.numel()
    target_indices = indices % target_count
    stop_hits = stops.find(indices // target_count)
    target_hits = targets.find(target_indices)
    count = paths.minute_marks.shape[1]
    is_stop = (stop_hits <= target_hits) & (stop_hits < count)
    is_target = (target_hits < stop_hits) & (target_hits < count)
    triggered = is_stop | is_target
    first = torch.minimum(stop_hits, target_hits).long()
    expiration = paths.expiration_price.expand_as(first)
    last_mark = expiration
    if count:
        last_mark = torch.where(
            triggered,
            paths.minute_marks.gather(
                1, first.clamp_max(count - 1).transpose(0, 1)
            ).transpose(0, 1),
            expiration,
        )
    side = -1 if paths.credit else 1
    slippage = is_stop.to(dtype=last_mark.dtype) * stop_slippage
    if target_slippage is None:
        limit_price = paths.entry_price * targets.levels[target_indices, None]
        last_mark = torch.where(is_target, limit_price, last_mark)
    else:
        slippage = slippage + is_target.to(dtype=last_mark.dtype) * target_slippage
    exit_price = last_mark - side * slippage
    profit = side * (exit_price - paths.entry_price)
    if paths.fees_per_side:
        sides = 1 + triggered.to(dtype=profit.dtype)
        profit = (profit * 100.0 - paths.fees_per_side * sides) / 100.0
    ror = profit / paths.risk * 100.0
    daily = ror.new_zeros((len(ror), paths.market_days))
    daily.scatter_add_(1, paths.trade_days.expand_as(first), ror)
    reason = (
        is_stop.to(torch.uint8) * STOP_LOSS + is_target.to(torch.uint8) * PROFIT_TARGET
    )
    return _ExitBatch(
        daily, ror, profit, exit_price, first.masked_fill_(~triggered, -1), reason
    )


def _batch_best(
    paths: StrikePaths,
    stops: _FirstHits,
    targets: _FirstHits,
    indices: Tensor,
    metric: Callable[[Tensor], Tensor],
    stop_slippage: float,
    target_slippage: float | None,
    win_counts: tuple[int, int] | None,
    incumbent_score: float,
) -> tuple[float, Tensor | None, int] | None:
    """Score qualifying paths and copy competitive tie indices to the CPU."""
    batch = _exit_batch(paths, stops, targets, indices, stop_slippage, target_slippage)
    daily = batch.daily_ror
    if win_counts is not None:
        wins = (batch.profit > 0).sum(dim=1)
        eligible = (
            ((wins >= win_counts[0]) & (wins <= win_counts[1])).nonzero().flatten()
        )
        if not eligible.numel():
            return None
        if eligible.numel() != indices.numel():
            indices = indices[eligible]
            daily = daily[eligible]
    values = metric(daily)
    if (
        not isinstance(values, Tensor)
        or values.shape != indices.shape
        or values.device != indices.device
        or not values.is_floating_point()
    ):
        raise ValueError(
            "metric must return a floating (batch,) tensor on the input device"
        )
    peak = values.max()
    score = float(peak.masked_fill(~torch.isfinite(values).all(), math.inf).item())
    if not math.isfinite(score):
        raise ValueError("metric must return finite values")
    tied = indices[values == peak].cpu() if score >= incumbent_score else None
    return score, tied, indices.numel()


def _win_count_bounds(
    trade_count: int, minimum: float | None, maximum: float | None
) -> tuple[int, int]:
    """Map inclusive win rates to attainable integer win counts."""
    if minimum is None and maximum is None:
        return 0, trade_count
    if not trade_count:
        return 1, 0
    counts = range(trade_count + 1)
    # Compare attainable rates directly to keep inclusive decimal endpoints.
    lower = bisect_left(counts, minimum or 0.0, key=lambda n: n / trade_count)
    upper = (
        trade_count
        if maximum is None
        else bisect_right(counts, maximum, key=lambda n: n / trade_count) - 1
    )
    return lower, upper


@torch.no_grad()
def score_exit_grid(
    paths: StrikePaths,
    stop_losses: tuple[float | None, ...],
    profit_targets: tuple[float | None, ...],
    metric: Callable[[Tensor], Tensor],
    *,
    stop_loss_slippage: float = 0.0,
    profit_taking_slippage: float = 0.0,
    profit_target_limit: bool = True,
    batch_size: int | None = None,
    memory_fraction: float = 0.5,
    min_win_rate: float | None = None,
    max_win_rate: float | None = None,
) -> ExitGridWinner | None:
    """Score exit pairs in stable stop-major order with bounded workspace.

    Keep every highest-scoring index and the first one's accounting. The market
    calendar includes zero returns for days with no accepted trade. Custom
    metrics must score each row independently and return finite floating scores.
    Win-rate bounds are inclusive and use only filled trades. Return None
    when no path qualifies.
    Limit targets fill at the trigger price without slippage.
    """
    if not stop_losses or not profit_targets:
        raise ValueError("Stop-loss and profit-target grids must be nonempty")
    if batch_size is not None and (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError("batch_size must be a positive integer")
    if (
        isinstance(memory_fraction, bool)
        or not isinstance(memory_fraction, (int, float))
        or not math.isfinite(memory_fraction)
        or not 0 < memory_fraction < 1
    ):
        raise ValueError("memory_fraction must be strictly between 0 and 1")

    trade_count = paths.entry_price.numel()
    lower, upper = _win_count_bounds(trade_count, min_win_rate, max_win_rate)
    if lower > upper:
        return None
    win_counts = None if (lower, upper) == (0, trade_count) else (lower, upper)

    device = paths.entry_price.device
    available = int(_available_memory(device) * memory_fraction)
    per_candidate = 192 * paths.entry_price.numel() + 32 * paths.market_days + 256
    cache_bytes = min(available // 8, 64 * 1024**2)
    stops = _first_hits(paths, stop_losses, stop=True, cache_bytes=cache_bytes)
    targets = _first_hits(paths, profit_targets, stop=False, cache_bytes=cache_bytes)
    target_slippage = None if profit_target_limit else profit_taking_slippage
    requested = len(stop_losses) * len(profit_targets)
    work_limit = min(
        batch_size or requested, (available - 2 * cache_bytes) // per_candidate
    )
    if work_limit < 1:
        raise MemoryError("Memory budget cannot accommodate one exit-grid candidate")

    offset = 0
    leaders = _ExitLeaders()
    while offset < requested:
        size = min(work_limit, requested - offset)
        try:
            best = _batch_best(
                paths,
                stops,
                targets,
                torch.arange(offset, offset + size, device=device),
                metric,
                stop_loss_slippage,
                target_slippage,
                win_counts,
                leaders.score,
            )
        except (RuntimeError, MemoryError) as error:
            if not _is_memory_error(error) or size == 1:
                raise
            work_limit = max(1, size // 2)
        else:
            leaders.update(best)
            offset += size
            continue
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.empty_cache()

    if not leaders.batches:
        return None
    tied_indices = (
        leaders.batches[0] if len(leaders.batches) == 1 else torch.cat(leaders.batches)
    )
    stop_index, target_index = divmod(int(tied_indices[0]), len(profit_targets))
    best_index = tied_indices[:1].to(device)
    winner = _exit_batch(
        paths,
        stops,
        targets,
        best_index,
        stop_loss_slippage,
        target_slippage,
    )
    return ExitGridWinner(
        winner.daily_ror[0],
        winner.ror[0],
        winner.profit[0],
        winner.exit_price[0],
        winner.exit_indices[0],
        winner.exit_reason[0],
        stop_losses[stop_index],
        profit_targets[target_index],
        leaders.score,
        leaders.evaluated,
        tied_indices,
    )
