# Selecting strategies that improve a constrained portfolio

**Recommendation.** Keep single-strategy tuning in `strategy_optimization`. Return a small, varied set of
candidates and the incumbent. Let `allocation` decide whether to replace it. The useful comparison is
the change in **portfolio log growth after both portfolios are reoptimized under the same risk rules**.
Keeping the incumbent is a valid outcome.

For the large strike grid, start with Sortino and additive return over RMS drawdown
in risk units. Test funded log growth on survivors. The most useful intermediate check in
the local sample was to substitute each candidate into the incumbent portfolio, keep relative weights
fixed, and resize the whole portfolio to the risk budget. Reserve a full allocation search for finalists.

[The comparison CSV](../../benchmarks/results/strategy_allocation_alignment.csv) contains 52 rows
covering the matched substitutions, second seed and historical split. The CSV's `current_score`
and the timing and memory measurements for limited ADD predate the division-by-zero fix.
For these rows, the restored score equals `1 + compounded_ratio` to CSV precision.

## What the two stages optimize

Let `x[t]` be the daily net return on trade risk in percentage points, `r[t] = x[t]/100`,
`T` the number of NYSE sessions and `A = 252 mean(x)`. One dollar of risk every time a trade
occurs is a useful interpretation of additive returns. `max_risk=5000` is an entry filter.
The actual risk of each position is the denominator. See
[entry validation](./_strike_selection.py#L375) and [exit accounting](./_strike_scoring.py#L250).

| Function or setting | What determines the ranking |
|---|---|
| `annualized_return` | Arithmetic `A`. On common dates this ranks by the sum of daily returns. |
| `sortino` | `A / (√252 × RMS(min(x, 0)))` over all sessions. |
| `sharpe` | `A / (√252 × sample_std(x))` over all sessions. |
| `return_over_add` | `A` divided by compounded RMS drawdown in percent, with a numerical floor. |
| `return_over_add_with_limit(10, 1)` | `A / max(10, drawdown_pct)` for nonnegative `A`. A multiplier above one creates an extra jump above the floor. Neither setting rejects a candidate. |
| `return_over_add_diff` | `A` divided by the RMS gap below peak cumulative profit, measured in hundredths of 1R with a numerical floor. |
| `return_over_add_diff_with_limit(12.5)` | `A / max(12.5, RMS_gap)` for nonnegative `A`. The floor represents 0.125R. |
| Allocation with `alpha=0`, `ADD_limit=-0.1` | Maximize historical cumulative log growth subject to a hard drawdown constraint, solvency and portfolio constraints. |
| Other allocation settings | Positive `alpha` adds `alpha × T × log(1 + signed_ADD)`. `objective="minimize_add"` minimizes drawdown severity, optionally subject to a CMGR floor. Without positive minimum growth, cash wins that objective. |

[Strategy metrics](./metrics.py#L65) add one and impose a positive numerical floor. The ratios
use a negative numerator directly. These details can collapse weak candidates into ties.
`with_scarcity_penalty` additionally weights scores by nonzero-day frequency.
[Filter optimization](./optimizer.py#L242) can apply complexity and exit-rule penalties to fitness.
[Strike optimization](./strike_optimizer.py#L462) retains the best score and selected ties after
eligibility checks. [Iterative optimization](./iterative_optimizer.py#L287) stops on strike scores.
The [single-strategy funded report](./_reporting.py#L83) uses historical ADD and the allocator's
default 100% cap after selection. It does not determine the strike winner.

### The allocation target

With effective daily portfolio returns `p[t]` after trade blocking, define

$$
G=\sum_t \log(1+p_t),\qquad
L_t=\sum_{i=1}^t \log(1+p_i),\qquad
D=\sqrt{\frac1T\sum_t (1-\exp(L_t-\max_{0\le s\le t}L_s))^2},\quad L_0=0.
$$

Each `p[t]` must be finite and greater than −1. The allocator stores `ADD = −D`.
The sample requires **Q90(D) ≤ 10%** across 4,096 paths of 512 days. This is equivalent to
`Q10(−D) ≥ −0.10`. The bootstrap samples whole days with replacement, preserving same-day
dependence and breaking serial order. Growth always uses the observed dates. Historical RMS
drawdown, maximum drawdown and reported growth-to-drawdown ratios answer different questions.
A 10% RMS constraint permits peak-to-trough losses larger than 10%.
See [the objective](../allocation/capital_allocation.py#L1077) and
[drawdown calculations](../allocation/_capital_allocation_drawdown.py#L15).

The 80% cap applies to each maximal group of pairwise overlapping strategies in ordinary daily
accounting. Disjoint groups can reuse capital. In the position ledger, reserved entry risk
governs whether new trades fit. [Option-leg conflicts](../allocation/_portfolio_blocking.py#L155)
can suppress another strategy's trades whenever a blocker has positive weight.
[Correlation bounds](../allocation/_strategy_selection.py#L45) are optional and absent in the
example. Growth and drawdown can reward diversification indirectly. A specific upper bound
on pairwise correlation requires `max_correlation`.

Consider a peer returning +20%, then −10%. One candidate matches the peer. A second loses
10%, then gains 20%. Both candidates have the same standalone growth, Sortino and historical
RMS drawdown at every solvent weight up to 80%. With no conflicts, 40% in each of the peer
and the second candidate earns 4% each day, giving a wealth factor of 1.0816. The matching
candidate and peer together can reach at most 1.16 × 0.92 = 1.0672 even before applying the
drawdown limit. A standalone metric cannot distinguish these opportunities consistently.

### Restored ADD baseline

The [compounded ADD ratios](./metrics.py#L115) use the allocator's
[compounded drawdown](../allocation/_capital_allocation_drawdown.py#L15) with initial equity one.
A loss of 100% or more takes equity to zero for the remaining sessions. The arithmetic numerator
retains the entire loss. An idle session contributes zero drawdown at a peak and repeats the
previous drawdown below a peak.

The earlier implementation used `S = cumsum(x)`, `H = max(0, running_max(S))` and the RMS of
`S/H − 1`. A leading zero produced `0/0`, and a first loss produced an infinite ratio.
On the full `pf_004_exp` calendar four of five strategies scored `1e-6`. After the fix,
`return_over_add_with_limit(10, 1)` scores range from 9.87 to 42.13 on the same calendar.

For a new funded-growth metric,
test solvency **after** applying the weight. Four of the five full-window ledgers have a net daily
loss exceeding 100% of trade risk at least once. A smaller funded position may still be solvent.

## How to size and score a single strategy

### Use units of trade risk for the additive floor

Define **1R** as one trade's initial risk. Convert the optimizer's percentage-point input once,
`r[t] = x[t]/100 = net P/L[t] / Risk[t]`, and hold the *dollar value of 1R* constant in the
additive simulation. A full loss is −1R before any extra fees or slippage. Accumulate the
normalized outcomes and measure the **difference** from the high-water mark, including the
zero starting point and every idle day.

$$
S_t=\sum_{i=1}^t r_i,\quad S_0=0,\qquad
D_R=\sqrt{\frac{1}{T}\sum_t(\max_{0\le s\le t}S_s-S_t)^2}.
$$

Both `D_R` and its floor are in R. Drawdown can exceed 1R. Never divide by the peak or clip
the gap at one. A gain raises the high-water mark, but it cannot dilute a subsequent loss
by increasing the denominator.

Suppose 1R is worth `f` times a fixed reference equity. Then RMS loss relative to that
reference is `f × D_R`. Let `b = abs(ADD_limit) = 0.10` be the proxy risk budget as a fraction
of reference equity, `F = max_total_allocation = 0.80` the maximum fraction for a standalone
strategy, and `A_R = 252 mean(r)` the annualized profit in R. For positive `A_R` the largest
size allowed by this linear model and its funded return satisfy

$$
f_{\rm linear}=\min(F,b/D_R),\qquad
A_R f_{\rm linear} = \frac{b A_R}{\max(D_R,b/F)}.
$$

The floor is **0.10 / 0.80 = 0.125R**. At a standardized stake of $1,000 per R the same gap
is $125. On the optimizer's original scale, multiply both numerator and denominator by 100,
giving the same ratio and a numerical floor of 12.5. That number measures hundredths of 1R.
It has no dependence on peak equity or the `max_risk` entry filter.
Use [`return_over_add_diff_with_limit(12.5)`](./metrics.py#L361) for this floor.
The [base metric](./metrics.py#L342) uses only the numerical floor.
Use `F` for zero drawdown and cash for nonpositive mean. A new metric can expose `b` and `F`
directly and compute the funded score, eliminating the need for a user-specified floor.

### Full losses and high profits

The floor limits how much size a low RMS can imply. It does not cap the score, largest daily
loss or maximum drawdown. For example, take a profitable 100-session path with one −1R
loss, a +1R recovery the next day and every other day at a peak. Its RMS is 0.1R. The linear
screen allows `f=0.80` even though that trade alone would lose 80% of equity. At that size a
subsequent +1R trade only takes compounded wealth from 0.20 to 0.36. Ranking by the actual
funded log growth on survivors captures this asymmetry.

For `Downshift_dt39_10` on the 970-session comparison window, 15 of 201 trades lost at least
1R net of fees. The worst lost 1.00269R. The largest additive gap was 1.556R, its RMS was
0.4782R and annualized profit was 11.927R. The ratio of 24.94 comes from the observed gaps
and profits. **The 0.125R floor never binds here.** A 1R floor would impose an extra 10%
standalone allocation cap under this sizing formula.

| Standalone sizing method, seed 42 | Weight | Historical compounded RMS | Bootstrap Q90 of compounded RMS |
|---|---:|---:|---:|
| Linear, observed `D_R = 0.4782R` | 20.91% | 11.17% | 20.80% |
| Compounded historical 1% grid | 18.00% | 9.46% | 17.85% |
| Linear, bootstrap `Q90(D_R) = 1.0057R` | 9.94% | 5.00% | 9.93% |
| Compounded bootstrap 1% grid | 10.00% | 5.03% | 9.98% |

Use bootstrap additive RMS as a **sizing estimate** on the shortlist. Because scaling by a
positive constant commutes with a quantile, the floor stays 0.125R when replacing `D_R` with
`Q90(D_R)`. For the two ORB and 16 Downshift ledgers, the estimated weights produced
compounded Q90 RMS of 9.62–10.12% across the two seeds, with eight of 18 above 10% at each
seed. These checks use the same 4,096 × 512 samples for sizing and evaluation. Verify the actual
compounded constraint before accepting a weight. The portfolio may assign a different weight
because of overlap, diversification and blocked trades.

If the mandate also limits a single loss, introduce an explicit stress scenario. With a stress
loss `L_R` in R including costs and a permitted equity loss `q`, require `f ≤ q/L_R`.
Equivalently use `max(D_R, b/F, b × L_R/q)` as the linear screen's denominator. For example,
`q=0.10` and `L_R=1.00269` imply `f ≤ 9.97%`. This is an optional **additional** risk limit.
The historical worst loss illustrates the calculation and gives no guarantee about future
losses. A portfolio-wide stress limit must consider simultaneous losses after blocking.
Keep this extra rule disabled for the current RMS-only comparison.

### Other screens

- **Capped Sortino.** For annualized downside deviation `σ−` use `A / max(σ−, B−/F)`, where
  `B−` is a budget in annualized downside-deviation units. There is no universal conversion
  from 10% RMS drawdown to `B−`. Estimate it on training folds using the distribution of
  `f_risk × σ−` for comparable strategies whose bootstrap risk limit binds. Compare against plain
  Sortino. It is cheap and insensitive to loss ordering, so it misses long periods underwater.
  See the [CFA Institute explanation of downside deviation](https://rpc.cfainstitute.org/-/media/documents/code/gips/the-sortino-ratio.pdf).
- **Quadratic log growth.** For fractional returns, `μ = mean(r)` and `m₂ = mean(r²)`,
  approximate daily growth by `f μ − f² m₂/2`. For positive mean, try
  `min(F, b/D_R, μ/m₂)` and score the actual `log1p` growth there after a solvency check.
  This accounts for volatility drag with one sizing estimate. Large option returns weaken the
  approximation. Use the exact search to check promising candidates.
- **Funded log growth.** Maximize `G(f) = sum(log1p(f r))` over solvent weights from cash to 80%
  with `D(f) ≤ 10%`. A positive metric such as `1 + 252 max(G)/T` preserves the ranking.
  Check the interaction with complexity and scarcity penalties and handle cash ties explicitly.
  A historical constraint is useful for screening. Retest finalists with the bootstrap.
  The general motivation is [risk-constrained Kelly sizing](https://web.stanford.edu/~boyd/papers/kelly.html).
  The exact RMS constraint here comes from this repository.

## Is a 1% allocation search viable?

**Use seven batched probes.** For fixed returns, `alpha=0` and weights `k/100` with `k=1…80`,
find the largest integer `k` satisfying all three conditions. Return cash if none pass.

1. All daily gross wealth factors at `k` are positive.
2. Historical RMS drawdown at `k` is at most 10%, or use the same bootstrap indices at every
   probe and test the 90th percentile of drawdown magnitudes.
3. `G(k/100) > G((k−1)/100)`. A strict comparison chooses the lower weight on ties.

Solvency is a prefix of the grid and concavity of log growth makes successive increments
nonincreasing. For a given day, the log equity relative to its peak is the minimum over all
interval log returns ending that day, including the empty interval. It is concave in the weight,
nonpositive and zero at weight zero. Hence it is nonincreasing for nonnegative weights on the
solvent domain. Each drawdown magnitude, its RMS and any fixed-sample quantile are
nondecreasing. The joint test therefore admits binary search.

Keep low and high indices per row, with one time series per candidate in each pass.
[The allocator already solves scalar sizing problems](../allocation/_add_constrained_kelly.py#L237).
Reuse its mathematics and drawdown implementation. Its diagonal allocation matrix and
single-winner reduction are unnecessary for batch scoring. For finer sizing use the same
feasibility test and `G′(f) = sum(r / (1 + f r)) > 0`, retaining the feasible lower endpoint
and checking the cap. The argument also applies to scaling an entire fixed portfolio mix.
It does **not** justify binary search over one sleeve added to a fixed background portfolio,
changes in active strategies, or a ledger where trades are skipped as size changes.

### CUDA timing

The supplied credit-spread grid expands to 44,701 possible strike pairs × 103 stops × 77 targets,
or 354,523,631 combinations before entry and win-rate filters. Each pair produces up to 7,931
exit candidates. Timings below are milliseconds per batch on the local RTX 3090, PyTorch
2.15.0, float64. Each value is the median of ten synchronized runs after warmup.

| Method | Metric only, 496 days | Metric only, 997 days | Including exit-grid scoring, 997 days |
|---|---:|---:|---:|
| Annualized return | 0.36 | 0.39 | 8.38 |
| Sortino | 0.63 | 0.71 | 8.08 |
| Limited ADD before the fix | 2.05 | 3.42 | 10.55 |
| Additive RMS difference | 5.14 | 2.76 | 9.73 |
| Historical funded growth, seven probes | 23.61 | 42.35 | 49.38 |
| Historical funded growth, 80 weights in groups of eight | 190.05 | 367.28 | 372.54 |

These were temporary compiled prototypes and synthetic batches, seed 101. Metric inputs used
31% active days, Gaussian active returns with mean 4 and standard deviation 38 percentage points.
The separate [exit-grid benchmark](./_strike_scoring.py#L383) used synthetic 245-minute paths,
`max_win_rate=0.95`, `stop_loss_slippage=0.05` and $1.60 fees per side. It excludes data loading,
strike selection, compilation, bootstrap and refinement. The two growth searches returned identical
scores across 15,862 synthetic rows and agreed on the saved ledgers. Small timing differences
between the cheap metrics varied by shape. The 997-day search cost about 4.7 times the pre-fix
exit-grid time, versus 35 times for the sweep. Benchmark with actual eligible counts before
enabling it for the entire grid. It is practical as a second pass.

## Budgeting memory for both optimizers

**Prefer seven sequential probes with a reusable workspace.** Have built-in metrics describe
their extra memory and allow opt-in calibration for custom CUDA metrics. Use a shared runner
outside `torch.compile` to enforce the budget by scoring smaller groups of rows. The existing
optimizer loops should still handle memory failures when the outer batch is too large.

### Where memory is currently estimated

- [Strike scoring](./_strike_scoring.py#L433) reserves two first-hit cache allowances and estimates
  `192 × trades + 32 × market_days + 256` bytes per exit candidate. The estimate is independent
  of the metric. The [metric call](./_strike_scoring.py#L285) happens with trade results still
  live and may hold both the original and win-rate-filtered daily matrices. On a recognized
  allocation failure the loop halves the batch and retries the same offset. The learned limit
  lasts for that strike pair.
- [Evolutionary strategy scoring](./optimizer.py#L251) defaults to 32 candidates per objective
  call. `observation_batch_size` controls [feature matching](./_evaluation.py#L132), while
  the metric still receives all days. The DNF engine accepts `objective_bytes_per_candidate`
  (default zero), `max_memory_bytes` and `memory_fraction`. Its
  [population planner](../algorithms/evolutionary_dnf.py#L427) also charges that per-candidate
  estimate against every population member. Passing the metric's batch workspace there could
  reduce population size and change the search. [Objective evaluation](../algorithms/evolutionary_dnf.py#L659)
  and [simplification](../algorithms/evolutionary_dnf.py#L757) already halve failing batches
  and reuse the smaller limit.
- [Iterative optimization](./iterative_optimizer.py#L322) shares the metric, device and memory
  fraction. Strike `batch_size` and entry `optimizer_parameters["objective_batch_size"]` are
  independent upper bounds. These are the existing controls to use before the proposed runner
  is available.

### Measured GPU workspace

A separate synthetic replay on the same RTX 3090 measured incremental peak tensor allocation
in MiB for 997 sessions. The metric columns start with the input tensor already resident.
Strike columns start with the paths resident and include `score_exit_grid`. The 32-row batch
matches the evolutionary callback's usual shape and dtype, excluding feature evaluation.
The sweep streams eight weights at a time. No bootstrap is included.

| Execution | Metric | 32 rows, float32 | 7,931 rows, float64 | Full strike batch, float64 |
|---|---|---:|---:|---:|
| Compiled | Limited ADD before the fix | 0.0015 | 0.062 | 243.0 |
| Compiled | Seven probes | 0.0029 | 0.363 | 243.0 |
| Compiled | Tiled sweep | 0.0044 | 1.575 | 243.0 |
| Eager | Limited ADD before the fix | 0.489 | 241.4 | 379.3 |
| Eager | Seven probes | 0.614 | 241.7 | 379.5 |
| Eager | Tiled sweep | 4.871 | 1,931.1 | 2,068.9 |

One warmup preceded three synchronized measurements per case, using
[PyTorch's peak allocated bytes](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.memory.max_memory_allocated.html)
minus the live allocation at the start of each call. The three peaks agreed per case.
These figures exclude compilation, cached unused blocks and allocations outside PyTorch.
Compiler fusion kept intermediate paths out of large tensors for these shapes. A single
materialized float64 matrix of 7,931 × 997 values occupies 60.33 MiB. Adding an axis of 80
simultaneous weights would take 4.71 GiB for that tensor alone. Plan for fallback when
compilation, shapes or devices change.

### Proposed memory contract and retry policy

1. **Describe extra workspace.** Accept an optional estimator alongside the existing callable,
   e.g. `workspace_bytes(rows, days, dtype, device)`. Capture search mode, weight tile,
   accumulation dtype and bootstrap configuration in the estimator. Return incremental peak
   bytes including outputs, temporary values, scan indices and reductions. Exclude the
   caller-owned daily input and already-resident state. Count shared draws and caches once.
   Keep the estimator separate from the compiled function so wrappers can propagate it and
   add their own work. Plain callables remain valid.
2. **Plan for simultaneous allocations.** Use the larger of evaluator peak and live tensors
   during scoring plus metric workspace. Split the current strike heuristic into these phases
   so a daily matrix is charged once. Plan for all rows qualifying, then use the actual eligible
   count. Reserve room for one scoring chunk when sizing the outer batch. For DNF, keep
   population storage separate from objective scratch and apply the new estimate to active
   batches in both evaluation and simplification. Honor existing explicit memory and batch
   caps without counting overlapping estimates twice.
3. **Bound each dimension.** Choose the largest safe candidate chunk within the remaining
   budget and recheck available memory before work. Reuse buffers across probes. Stream
   weights for sweeps and bootstrap paths in groups, following the
   [allocator's memory model](../allocation/_capital_allocation_memory.py#L17).
   Retain one RMS per candidate per resample for an exact quantile. Never average chunk
   quantiles or build a candidates × weights × runs × days tensor. Use the same resample
   indices across candidates, chunks and retries.
4. **Calibrate opaque metrics only when appropriate.** For deterministic, row-independent
   callbacks, optionally warm up on representative nonzero paths, then measure small and
   larger safe batches with the same calendar, dtype, device and compilation mode. Record
   fixed and incremental costs, allow headroom and validate the proposed size. Isolate
   peak-stat resets from other GPU work. Cache by metric configuration, shape and backend
   for the run. Repeat after meaningful changes. Skip extra calls for stateful callbacks.
   On CPU or without a reliable estimate, use conservative explicit batch caps.
5. **Recover without changing results.** On a recognized out-of-memory error, release temporary
   references and halve the metric chunk or tile. Retry only uncommitted work. If a single row
   cannot fit alongside the outer batch, let the existing optimizer shrink that batch. Retain
   reduced limits across comparable strike pairs and generations. Propagate unrelated errors
   and irreducible one-row failures. Preserve candidate order, ties and objective counts.

Test with mocked budgets and injected failures in both optimizers, including DNF simplification,
filtered strike ties and iterative handoff. Require the same scores, winners, population size
and bootstrap draws as an unchunked reference when only metric scratch is constrained.
Add CPU and CUDA coverage for eager and compiled paths and check that changing days or dtype
invalidates cached measurements.

## What happened when a strategy was replaced

I used the [CSV loader and block rules](../allocation/portfolio_allocation.py#L535) and
[the core allocator](../allocation/capital_allocation.py#L106) on a fixed NYSE calendar for
each comparison. The core exposes `bootstrap_seed`. I used CUDA seeds 42 and 314, float32
portfolio inputs, `alpha=0`, a 0.2 initial grid, eight refinements dividing the step by two,
`approximate_add_search=False` and the stated cap, ADD, bootstrap and fee settings. Each swap
kept the slot and four peers, rebuilt the block list and reoptimized all five weights. Both sides
used the same resampled day indices. Local refinement can miss better portfolios.

The complete `pf_004_exp` baseline spans 997 sessions from 2023-01-04 to 2026-12-23. All five
strategies overlap. At seed 42 the search used **55.70%** of capital, achieved `G=17.271` and
had 5.24% historical RMS drawdown versus 9.997% bootstrap risk. The drawdown limit was
binding in practice with considerable room under the 80% cap. Pairwise raw correlations
ranged from −0.201 to +0.203, yet 94 blocking relationships affected 92 strategy-days.

### ORB substitution

`pf_008_exp/ORB60_high_opt04.csv` matches `pf_006/optimized.csv` byte for byte. The other four
files in `pf_008_exp` match `pf_004_exp`. I used 496 sessions from 2025-01-02 to 2026-12-23,
including idle days at the boundaries, assuming coverage through the incumbent's last opening.
I treated the saved ledgers as gross P/L and deducted $0.80 per leg per transaction side once.

| Seed 42 | ORB incumbent | Saved replacement |
|---|---:|---:|
| Trades | 154 | 145 |
| Annualized arithmetic return on trade risk | 510.04% | 1,648.13% |
| Limited ADD before the fix | 0.000001 | 0.000001 |
| Restored `return_over_add_with_limit(10, 1)` | 21.606 | 17.598 |
| Sortino before score shift | 5.14 | 3.86 |
| Additive return / floored RMS difference | 24.36 | 6.09 |
| Historical 1% grid, weight and single-strategy `G` | 46%, 4.106 | 3%, 0.881 |
| Portfolio bootstrap risk at original weights | 10.00% | 52.15% |
| Reoptimized ORB weight | 29.53% | 2.50% |
| Reoptimized portfolio `G` | 11.542 | 8.471 |

The higher arithmetic return came with much larger risk. Both rows start with idle days.
The second seed gave the same direction, 11.528 to 8.540. The saved files do not establish
which score created the replacement. The current [local harness](../../test_tmp2.py#L64)
overwrites its compiled metric with `annualized_return` and evaluates a separate baseline
configuration. I used the actual incumbent ledger. I did not repeat the Oracle strike search
or assume identical historical execution models.

### Downshift substitutions

I compared `Downshift_dt39_10` with the other 15 standard `Downshift_dtNN_NN.csv` variants
in `pf_004_exp copy`, excluding the separately filtered `10+` file. All use the common
2023-01-09 to 2026-11-18 window of 970 sessions. The table gives **Spearman rank correlation
with reoptimized portfolio G** across 16 ledgers. The last column counts how often a higher
screen score than the incumbent corresponded to higher portfolio growth for seed 42.
For context, 12 of 15 alternatives improved growth overall.

| Screen | Seed 42 | Seed 314 | Improved among those preferred |
|---|---:|---:|---:|
| Arithmetic return | −0.124 | −0.015 | 4/4 |
| Limited ADD before the fix, paths starting with gains | 0.703 | 0.676 | 12/14 |
| Restored limited ADD at 100% risk, 10-point floor | −0.103 | 0.009 | 4/4 |
| Sortino | 0.394 | 0.385 | 7/8 |
| Additive return / RMS difference, 0.125R floor | 0.341 | 0.285 | 7/8 |
| Standalone growth, historical ADD, 1% grid | 0.368 | 0.318 | 8/8 |
| Standalone growth, bootstrap ADD, 1% grid | −0.009 | 0.000 | 1/1 |
| Standalone growth, bootstrap ADD, finer sizing | 0.132 | 0.082 | 7/8 |
| Portfolio growth at incumbent weights, risk unchecked | 0.382 | 0.465 | 7/7 |
| Resize incumbent mix after swap, 256 paths, 1% grid | 0.891 | 0.918 | 11/11 |
| Resize incumbent mix after swap, 4,096 paths, 1% grid | 0.906 | 0.965 | 11/11 |

The old score happened to rank this family well, but prepending a single zero would destroy
that ranking. The smallest additive RMS was 0.3675R, so these data cannot
distinguish a 0.10R floor from 0.125R. Historical sizing left **all 16** standalone bootstrap
risk estimates above 10% at seed 42, ranging from 15.05% to 21.20%. Finer sizing helped with
rounding but could not capture interactions with peers.

For the portfolio screen, take the incumbent weight vector, divide by its sum, substitute the
new ledger and recompute blocks. Size this fixed mix from 0 to 80%, using the same growth
objective and sampled days. The 256-path version uses the first 256 of the 4,096 paths.
It picked `dt45_10` for both seeds. Full search favored `dt43_20` at seed 42 (18.609 versus
18.577 for `dt45_10` and 17.131 for the incumbent) and `dt45_10` at seed 314. These are
in-sample diagnostics with shared data and draws. The fixed mix can penalize a candidate that
needs a very different weight, as in the ORB example.

### One chronological check

Using only the first 498 sessions through 2024-12-31 for scoring and allocation, seed 42,
I froze each portfolio's weights and replayed the next 472 sessions through 2026-11-18.
The later bootstrap diagnostic resamples those later portfolio returns, with the same 4,096 × 512
settings and three fresh CPU seeds. It does not influence selection.

| Downshift | Later `G` | Realized RMS | Maximum drawdown | Median later Q90 RMS |
|---|---:|---:|---:|---:|
| `dt39_10` incumbent | 8.693 | 5.09% | 22.91% | 8.89% |
| `dt40_15` training choice | 9.908 | 5.93% | 26.77% | 10.21% |

Sortino, the additive ratio, both 1% standalone searches, the 256-path mix and full training
allocation all selected `dt40_15`. It improved growth but exceeded the later 10% bootstrap
threshold in all three resamples (10.20–10.31%). That is a warning about sizing stability.
These were pre-existing, related ledgers, with unknown prior selection. One split cannot
estimate the probability of successful future replacements.

## Implementation plan

1. **Make returns comparable.** Keep the restored ADD regression tests. Test prolonged
   underwater gaps and recovery after a full trade loss at fractional size. Introduce
   separate names for a positive RMS budget, a capital fraction and a derived denominator floor.
   Add a round-trip test that checks net daily returns, activity and conflict metadata through
   export and reimport. With gross peer ledgers and `fees_per_leg=0.8` in allocation, specify
   `output_csv` and `ignore_fees_for_output=True` in [strike export](./strike_optimizer.py#L513).
   Otherwise the default net P/L incurs fees twice. Keep slippage in fills, allow for CSV rounding
   and prefer full precision in memory. Preserve idle sessions, including half-days, and distinguish
   inactive NaN from active breakeven zero. Replay the actual baseline under the same eligibility,
   entry, stop, target, spread and missing-quote rules as the candidates.

2. **Add independently testable single-strategy scores.** The two additive RMS metrics
   are available in [`metrics.py`](./metrics.py). Batched funded growth remains a separate step.
   Share the fractional log drawdown routine with allocation on fresh storage.
   Test the 0.125R boundary, scale equivalence, cash, cap, input preservation and CPU/CUDA agreement.
   Compare the binary search against exhaustive grid results and the continuous scalar
   allocator, including weights below 1%, losses worse than −100% and shared bootstrap paths.
   Benchmark actual strike and filter batches separately. Keep the existing defaults until
   validation identifies a better choice.

3. **Budget metric memory before integrating the new scores.** Implement the
   [shared runner and tests](#budgeting-memory-for-both-optimizers). Prefer the seven-probe
   search. Require the sweep to support bounded tiles and use it as a correctness reference.
   Confirm that a metric's workspace cannot inadvertently shrink the DNF population.

4. **Retain alternatives during search.** Add optional streaming top-K retention to both
   [exit batches](./_strike_scoring.py#L273) and [strike pairs](./strike_optimizer.py#L462).
   Preserve current tie handling for the single-winner interface. Store configurations, dates,
   activity and enough fill metadata for exact replay. For iterative runs, retain the matching
   entry conditions. Start by comparing shortlist sizes of 16, 64 and 256 unique candidates.
   Include the incumbent, leaders by additive ratio and Sortino, and candidates that lose on
   different days from funded peers. Deduplicate near-identical outcomes while retaining
   differences in leg conflicts. Apply the growth search to survivors.

5. **Let allocation rank replacements.** Insert each finalist in the same slot, remove the old
   ledger, rebuild overlap, blocking and correlations, and compare with the unchanged baseline.
   Try the 256-path fixed-mix screen with shared draws. Also try smaller and larger relative
   weights for the replacement, or a positive trial weight if the incumbent is unfunded.
   Respect every overlap budget. Use the position simulator when exposure can change execution.
   Fully reoptimize the incumbent and a few diverse finalists with the production settings.
   Expose `bootstrap_seed` in the CSV facade or pass shared indices through a comparison helper.
   Report `ΔG`, selected weights, Q90 RMS, maximum drawdown, blocked trades and simultaneous losses.
   If a firm correlation ceiling is required, apply the same `max_correlation` to every solve.
   Evaluate low correlation on funded strategies and inspect joint losses on bad portfolio days.

6. **Validate the whole decision.** Extend [walk-forward allocation](../allocation/walk_forward_allocation.py#L103)
   to repeat strategy training, shortlisting and allocation inside each training fold. Rolling
   allocation alone can leak future observations if the strategy was tuned on the full history. Tune shortlist
   size and any risk buffer on inner folds. Freeze rules and weights for each outer test, with
   appropriate lookback and embargo. Compare paired realized log-growth changes, the fraction
   of successful replacements, risk breaches and their severity, and runtime. Check shortlist
   recall and the gap to fully rescoring every candidate on small grids. Repeat with independent
   bootstrap draws and stress clustered losses using contiguous blocks. Keep the incumbent
   when gains are unstable or the risk test fails. Predefine the decision thresholds before
   the final evaluation to reduce [selection bias from repeated backtests](https://escholarship.org/uc/item/4w1110bb).

### Reading the comparison CSV

Each row identifies a strategy, common scoring dates and seed. Only the rows ending in 2024
have later-period fields. `blocks` counts distinct blocking triples. All `_g` columns are cumulative
natural log growth. Drawdowns are positive fractions and weights are fractions unless labeled
`_pct`. `_pp` denotes percentage points. `current_score` includes the pre-fix shift and floor.
Sortino and the two ratio columns omit the shift. `compounded_ratio` uses the documented
100%-funded compounded path with absorbing bankruptcy and a 10-point denominator floor.

Divide `additive_rms_pp` by 100 for historical RMS in R. Across the 52 rows,
`return_over_add_diff_with_limit(12.5)` reproduces `1 + additive_ratio` to CSV precision.
In the full-window rows,
`additive_q90_r` is the bootstrap Q90 of additive RMS in R, `additive_weight` is the
resulting linear sizing estimate and `additive_funded_q90` is the compounded Q90 at that
weight. All three use 4,096 paths. These diagnostics were excluded from the chronological
selection experiment and are blank in its 498-session training rows.

`solo_hist` uses the historical 1% grid. `solo_hist_q90` measures bootstrap risk at that weight.
`solo_boot` uses 4,096 paths on the same grid. `fixed` keeps the original weights, even if the
result violates the risk limit. `mix256` and `mix4096` resize that portfolio on the 1% grid.
`fine` denotes 14 derivative-and-risk bisections with 4,096 paths. `weight_*` and `portfolio_*`
come from full reallocation. `later_q90_median` uses CPU seeds 123, 456 and 789. All ledger-based
comparisons use the local snapshot, with single-strategy calculations promoted to float64 after
loading the allocator's float32 returns.
