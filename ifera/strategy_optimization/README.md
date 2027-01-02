# Strategy optimization

`ifera.strategy_optimization` reads one strategy from
`DATA_FOLDER/results/portfolios/<portfolio>/<strategy>.csv`. It supports one
same-day, 0DTE trade per market day, with the allocation package's option leg
syntax and CSV timestamps. The original CSV is retained; exports go under
`DATA_FOLDER/results/strategy_optimization/<portfolio>/` by default.

Configure the SQLAlchemy Oracle connection through environment variables or `.env`:

```dotenv
IFERA_DB_USER=iferaro
IFERA_DB_PASSWORD=iferaro
IFERA_DSN=IFERA1
```

These are the supplied local, read-only development credentials. Other databases
should supply their own credentials. Oracle Net configuration must resolve the
DSN, or it can be an Easy Connect string such as `host:1521/service`.

```python
from datetime import date

from ifera.strategy_optimization import (
    optimize_strategy_from_csv,
    return_over_add,
)

result = optimize_strategy_from_csv(
    "pf_005_exp",
    "AftPC2_raw",
    mode="combined",  # entry_filter, early_exit, or combined
    metric=return_over_add,
    optimizer_parameters={
        "max_conjunctions": 5,
        "max_population": 256,
        "generations": 100,
        "seed": 42,
        "objective_batch_size": 16,
    },
    exit_slippage=0.05,
    # start_date=date(2023, 3, 1),
    # end_date=date(2026, 11, 12),
    # features_file="my_features.yaml",
    # output_csv="optimized.csv",
)

print(result.conditions)
print(result.statistics)
print(result.conditions_yaml)
```

Constructor hyperparameters and `max_population`/`generations` belong in
`optimizer_parameters`. Feature counts and initial restriction requirements
follow from the selected features and mode. The returned result includes
the optimizer result tensors, selected features, winning trades, complete daily
calendar, allocation-adjusted statistics, capital allocation fraction, objective
and fitness histories, export path, and plot.
Use `show_plot=False`, `show_progress=False`, or `print_report=False` for batch
runs. `market_data_source` can supply a caller-owned `OracleMarketDataSource`
with a SQLAlchemy engine, or an offline object implementing
`load(StrategyData, lookback_days=400) -> MarketData`.

Use inclusive `start_date` and `end_date` to select a window covered by Oracle.
Dates are never silently dropped: the selected calendar retains no-trade
sessions, and missing trade-minute data raises an error. The indicator lookback
extends before the selected start and may precede Oracle's loaded history;
missing daily bars can be supplied by Yahoo as described below.

## Strike selection grid search

`optimize_strike_selection_from_csv` reads the `Opened`, `Symbol`, and
`Type` columns from a strategy CSV. It builds new positions from the entry
minute's 0DTE chain and compares strike methods, stop losses, and profit targets.
Use a single strategy type per file, with at most one entry per market day.
Supported types are short put spread, short call spread, long put spread,
long call spread, long put, and long call. The CSV can use compact types like
`shortputspread`. Half-day entries are skipped, and half days remain in the
metric calendar with zero return.

```python
from datetime import date

from ifera.strategy_optimization import (
    optimize_strike_selection_from_csv,
    return_over_add,
)

winner = optimize_strike_selection_from_csv(
    "pf_005_exp",
    "AftPC2_raw",
    start_date=date(2026, 11, 2),
    metric=return_over_add,
    # config_file="strike_grid.yaml",
    # output_csv="optimized_strikes.csv",
)
print(winner.first_leg, winner.second_leg, winner.stop_loss, winner.profit_target)
print(len(winner.winning_configurations), winner.winning_configurations[:5])
print(winner.objective_value, winner.trades)
```

The result's `winning_configurations` sequence summarizes exact ties for the
highest objective in grid order. For each leg pair and profit target, it keeps
only the disabled stop if that choice tied. Otherwise it keeps the lowest and
highest tied stop for each method. The same rule applies to targets with the
legs and stop held fixed. Both rules use the original ties, and a configuration
must pass both to appear in the sequence. Filtering leaves the score and
`evaluated` count unchanged.

The top-level settings, trade ledger, daily percentage RoR, and optional
`output_csv` describe the first retained configuration. Floating-point
columns are written to CSV with two decimals.
Scoring and the in-memory result use full precision. Custom metrics receive a
floating tensor shaped
`(candidates, market days)` with zero for days without trades. The optimizer
uses CUDA when available. Use `device="cpu"` to choose CPU and `batch_size`
to cap the number of candidate rows per metric call.

Set `min_win_rate` or `max_win_rate` to filter each strike, stop, and
target combination before scoring. Both are optional inclusive fractions from
0 to 1. A win is a filled trade with strictly positive P/L after slippage and fees.
Breakeven trades count toward the denominator, and skipped trades and idle
sessions are excluded. The result's `evaluated` count includes paths scored
by the metric. The search raises an error if every path misses the bounds.

The packaged [default grid](default_strike_grid.yaml) covers both credit and
debit strategies. A custom grid can list individual values and inclusive
`{start, stop, step}` ranges together. Duplicate numbers are consolidated and
sorted within each method. Use YAML `null` to disable a stop or target.
Percentages use percentage points, so `0.1` means 0.1%.

```yaml
first_leg:
  credit:
    delta: [{start: 0.2, stop: 0.4, step: 0.05}]
    percent: [-0.1]
    std30: [-0.25]
second_leg:
  credit:
    delta: [0.1, 0.2]
    offset: [5, 10, 15]
    std30: [-0.1, 0.1, 0.25]
stop_loss:
  percent: [{start: -200, stop: -100, step: 25}, -50, null]
  ror: [-50, -25]
  moneyness: [-0.1, 0, 0.1]
profit_target:
  percent: [25, 50, 75, null]
  ror: [50, 100, 150]
```

Each configuration picks one stop and one target. The optimizer combines
the choices within each dimension in `percent`, `ror`, then `moneyness` order.
It keeps equal values from different methods as distinct choices. A `null`
in any method adds one disabled choice at the end of that dimension.

- `percent` measures P/L against the filled entry premium. Debit stops must
  exceed -100% and credit targets must be below 100%.
- `ror` measures P/L against the maximum loss at entry. For a credit spread,
  risk is the strike width minus the filled credit. For a debit position,
  risk is the filled debit. RoR stops must exceed -100%. RoR targets can
  reach or exceed 100% for both credit and debit positions.
- `moneyness` is available only for stops. It triggers when the most ITM
  leg reaches or exceeds the configured percentage, even if the trade is
  profitable. Calls use `100 * (spot - strike) / strike` and puts use
  `100 * (strike - spot) / strike`, as in `position_itm_pct`. A negative
  threshold can trigger while the option is still out of the money.

Named exits appear in the results as `StrikeMethod(method, value)`. A bare
list such as `stop_loss: [-50, null]` retains the original premium-based
behavior and numeric results. Numeric exits in a `StrikeGridConfiguration`
also retain that meaning.

First-leg `percent` and `std30` targets offset the underlying price in the
call direction, with the sign reversed for puts. `std30` uses the sample
standard deviation of the last 30 close-to-close percentage changes, which
requires 31 completed market closes. The configured multiplier scales that
percentage offset from the current underlying price. Second-leg `percent`
offsets the first strike by a percentage of the underlying price. `offset`
does the same in fixed price points and requires an exact listed strike.
Second-leg `std30` pairs only with first-leg `std30`. Both use the current
underlying as their reference price. The second multiplier must be strictly
greater than the first, placing the second target farther out of the money
for calls and puts. Add a `std30` list under the matching `second_leg` credit
or debit group in a custom grid to enable it.

Second-leg `delta` is available only with a first-leg delta. Put delta targets
reverse sign. The first leg must be strictly more in the money for every
spread. On normally ordered debit chains, the configured higher second-leg
delta targets generally fail this check. Percent and exact-offset wings remain
available. Single-leg strategies ignore the second-leg dimension.

Entry filters require positive leg bids and a positive spread bid. The position
midpoint before slippage must exceed `min_mid_price` (0.10). Set `max_mid_price`
to cap the midpoint in option price points or `max_risk` to cap the one-contract
position's risk in dollars. Both caps are inclusive and default to `None`.
Risk uses the filled entry price after slippage and before fees. The bid/ask
spread must be at most `max_bid_ask_spread` (2.00). A strike selection is excluded if its fraction
of skipped full-day trades exceeds `max_invalid_fraction` (0.20). The entry
mid is adjusted by `entry_slippage`, in option price points for the whole
position. Trigger comparisons use the filled entry price before fees.

Stops and targets trigger at the first eligible minute after entry, using
simultaneous mid quotes. A stop takes priority if both trigger in the same
minute. A vertical spread midpoint outside zero to the
strike width is treated as missing, so it cannot trigger an exit. By default,
`profit_target_limit=True` fills at the configured target price with zero
slippage, even when the triggering midpoint is more favorable. Set
`profit_target_limit=False` to fill at the triggering midpoint adjusted by
`profit_taking_slippage`. Stops fill at the triggering midpoint adjusted by
`stop_loss_slippage`. Both slippage values are in whole-position price points.
Without a trigger, the trade settles at intrinsic value using the exact 16:00
underlying observation, with zero exit slippage. The strike grid deducts
`fees_per_leg` after determining the fill price for realized P/L and scoring.
An entry with missing settlement data is skipped. An offline source can
implement `StrikeMarketDataSource` to supply entry chains, closing spots, and
selected-contract paths. For moneyness stops, `load_paths` must include
`underlying_price` at the quote minute. Missing or nonpositive underlying
prices cannot trigger these stops.

### Evaluate one strike configuration

Pass the method names and values from the grid directly as a
`StrikeGridConfiguration`. You can also pass `winner.winning_configurations[0]`
from an earlier search. The helper prints and returns the score, or prints
the rejection reason and returns `None`.

```python
from ifera.strategy_optimization import (
    StrikeGridConfiguration,
    StrikeMethod,
    evaluate_strike_selection_from_csv,
    return_over_add,
)

score = evaluate_strike_selection_from_csv(
    "pf_005_exp",
    "AftPC2_raw",
    StrikeGridConfiguration(
        first_leg=StrikeMethod("delta", 0.25),
        second_leg=StrikeMethod("offset", 5),
        stop_loss=StrikeMethod("moneyness", 0.1),
        profit_target=StrikeMethod("ror", 50),
    ),
    metric=return_over_add,
    fees_per_leg=0.80,
)
```

## Iterative strike and entry optimization

```python
from ifera.strategy_optimization import optimize_iterative_strategy_from_csv

strike_result, entry_result = optimize_iterative_strategy_from_csv(
    "pf_005_exp",
    "AftPC2_raw",
    max_iterations=5,
    output_csv="optimized.csv",
    preserve_best_filters=True,
    preserve_history=True,
)
```

Iteration 1 runs strike selection on all original openings and sets the
baseline objective. It counts toward `max_iterations`. From iteration 2,
the entry filter evaluates all original openings that pass the per-trade
sanity checks under the previous winning strike, stop loss and profit target.
Strike selection then searches the openings accepted by that filter. Both
stages use the original market calendar and charge `fees_per_leg` once.
With `preserve_best_filters=True`, the previous winning DNF seeds the next
entry search starting in iteration 3.

The loop stops at the iteration limit or when the **strike objective** ties
or falls below the previous iteration's strike objective. It returns the last
completed iteration, including the one that triggered early stopping. If a
filter accepts no trades, the loop stops before another strike search and
returns the previous completed iteration. When only the baseline completes,
the return value is `(strike_result, None)`.

The final CSV and printed statistics use the last strike winner's trades.
The entry result retains the prices used to select those openings. Its
conditions YAML replays that filter on the corresponding `entry_input.csv`.
With `show_progress=True`, the iteration bar displays the best strike
objective, the current entry score when available, and the winning settings
such as `delta(0.2)/offset(5) SL=percent(-50%) PT=ror(25%)`.

`preserve_history=True` requires an explicit `output_csv` and replaces the
contents of `_optimizer_history` beside it. Each completed iteration saves
`strike.csv` and a `results.pt` snapshot of the returned pair. From iteration
2, it also saves the full-precision `entry_input.csv`, `entry_filter.csv`
and the entry conditions YAML.

## Saved conditions and replay

An optimized entry or exit rule is saved in `<output stem>.conditions.yaml`
beside the CSV. `result.conditions_yaml` returns this path. The sidecar contains the final
simplified entry filter and/or early-exit rule, the resolved definitions of
referenced features, exit slippage, fees, indicator lookback, and the selected
date window, including idle market sessions at its boundaries.

Use the saved conditions to recreate a modified CSV without running evolution:

```python
from ifera.strategy_optimization import apply_strategy_conditions

recreated_csv = apply_strategy_conditions(
    raw_csv="data/results/portfolios/pf_005_exp/AftPC2_raw.csv",
    conditions_yaml=result.conditions_yaml,
    output_csv="recreated.csv",  # optional
    # market_data_source=offline_source,
    # device="cpu",
)
```

The helper returns the output `Path`. Its default destination is
`<output stem>_recreated.csv` beside the YAML. It accepts any raw CSV path; the
source does not have to be inside a portfolio directory. The original CSV and
condition YAML are protected from overwrite. Column names, order, and extra
ledger fields are preserved using the same accounting/export path as optimization.
Replay does not run a metric, simplification, capital allocation, or plotting.

The versioned YAML has separate `entry_filter` and `early_exit` clause lists:
an empty list is FALSE and a list containing an empty clause is TRUE. Only active,
applicable restrictions are saved. Boolean false literals remain explicit.
Continuous limits are authoritative normalized float32 values, marked by
`threshold_units: normalized`, so saving/loading cannot change an inclusive
threshold through display rounding. `human_readable` contains the corresponding
conditions in original units for inspection.

Feature definitions are snapshots: replay does not reload the current feature
templates or default feature list. It honors the saved date window, lookback,
normalization, granularity, whole-combination slippage, and fees. Referenced features
still use their registered calculator code and underlying/option data, including
daily-history and event caches. Exact CSV reproduction therefore requires the
same original ledger, calculator behavior, and market/event data. A caller-owned
`market_data_source` works as in optimization.

## Conditions and accounting

An active conjunction ANDs its restrictions; conjunctions are ORed. Inactive
conjunctions are false and unrestricted features are omitted. An active clause
with no applicable restrictions is true. Combined mode assigns the first
`ceil(max_conjunctions / 2)` slots to entry and the rest to exit. Category masks
exclude entry-only features from exit evaluation and exit-only features from
entry evaluation. A single combined conjunction therefore provides an entry
filter with no early-exit clauses.

In early exit and combined mode, each exit clause starts with at least one
exit-only restriction that survives threshold rounding. This applies to the
initial population when the feature file includes an exit-only feature.
Evolution can then add or remove restrictions.

Complexity penalties count each feature's lower and upper bounds separately
after rounding. Multiple active clauses that set a lower bound on the same
feature incur one charge, even if their thresholds differ. The same applies
to upper bounds. For Boolean features, true and false count separately.

With two or more conjunction slots, each offspring has a 0.1% chance of
copying one random slot's bounds and activation flag over a different slot.
Set `conjunction_copy_rate` in `optimizer_parameters` to adjust this probability
or set it to `0` to disable copying.

Set `"missing_exit_only_penalty": 2.0` in `optimizer_parameters` to halve a
candidate's complexity-adjusted fitness when any active exit clause has
applicable restrictions but no exit-only restriction. The divisor applies
once per candidate and uses rounded thresholds. Inactive clauses, entry
clauses, and fully unrestricted exit clauses are exempt. The default is
`1.0`, which leaves the fitness unchanged. The raw metric score is preserved.

Entry is evaluated at its minute snapshot. Exits are evaluated at each whole
minute strictly after entry and strictly before the recorded close; the first
matching minute wins. Complete simultaneous leg quotes are required for exit
marks. Missing underlying/option minutes raise an error rather than shifting
the exit to a later available quote. An absent leg's delta restriction is
ignored for that trade. Missing data for an existing leg or an indicator fails
restricted conditions; unrestricted conditions still pass.

Option marks use the signed sum of all long leg midpoints minus short leg
midpoints. Slippage is an adverse **whole-combination price-point amount**:
`P/L = (signed_combo_mid - slippage - signed_entry_debit) * 100 * Quantity`.
For a credit spread opened at 2.00, closed at 1.00, and slippage 0.05, the
one-combo profit before fees is $95. Slippage is applied once per combination,
irrespective of leg count. Original closes retain their recorded prices and status.
CSV `Risk`, `Premium`, and `P/L` are position totals; `Max Profit`/`Max Loss`
are per-combination values in the source format. Repriced exports update Closed,
Status, P/L, ROR, closing prices, underlying at close, and Return % when present,
while preserving all fields and their order.

Both optimizers accept `fees_per_leg=0.0`. The amount is in dollars per
option leg, contract, and transaction side. Expired trades incur entry fees
only. Executed exits incur entry and exit fees. Fees reduce realized P/L and
RoR while risk and quoted prices retain their original values. For example,
a two-leg position with three contracts and a fee of `0.65` costs $3.90 at
expiration or $7.80 with an executed exit. By default, output CSVs include
these fees in P/L. Use zero additional fees when allocating those net trades.

For `optimize_strike_selection_from_csv` and `optimize_iterative_strategy_from_csv`,
set `ignore_fees_for_output=True` and supply `output_csv` to export the winning
trades with pre-fee `P/L` and `ROR`. The export uses the actual fills, including
slippage. Both optimizers use the configured fees for scoring and returned
results. The iterative report, history files and automatic default CSV also
include fees.

## Features

[`feature_templates.yaml`](feature_templates.yaml) owns the calculator metadata:
type, category (`entry`, `exit`, `any`), normalization bounds, optional continuous
`granularity`, and required calculator parameters.
[`default_features.yaml`](default_features.yaml) lists the 65 default feature
instances. A custom features file contains only the `features` mapping; it may
select a subset or add instances with different calculator parameters:

```yaml
features:
  is_monday:
    template: is_day
    day: Monday
  rsi_14_intra:
    template: rsi
    days: 14
    days_ago: 0
    min_value: 20
    max_value: 80
  return_on_risk:
    template: ror_pct
```

Continuous feature instances can override `min_value` and `max_value`
independently. An omitted bound inherits the template's value. The resulting
bounds must be finite, with the minimum strictly below the maximum. These
bounds govern normalization, threshold rounding, and saved rules. Boolean
features retain their 0/1 bounds and are placed first automatically.
Continuous observations are clipped and normalized to [0, 1] without
rounding. To add a calculator, register it in `_features.py` and declare
its metadata in `feature_templates.yaml`. No code is evaluated from YAML.

Continuous templates may declare a positive, finite `granularity` in original
feature units. Thresholds are rounded to the nearest multiple of this value,
using ties-to-even, and clipped to the feature's minimum/maximum before entry
or exit decisions and objective calculation. Complexity penalties, returned
winning bounds, and condition printouts use the same effective rounded rules.
Exact normalized 0/1 endpoints retain their unrestricted-tail meaning, including
when a feature's minimum or maximum falls between grid points. Observations
are never rounded. Omitting `granularity` or setting it to `null` disables
threshold rounding; Boolean templates do not accept it.

The packaged defaults use 60 seconds for time, one dollar for premium and risk,
one minute for minutes since entry, one million for GEX amounts, and 0.01 in the
respective units for other continuous templates. For example, a time threshold
of 10:14:23 becomes 10:14:00 and an RSI threshold of 55.123 becomes 55.12.
Threshold printouts retain
the configured precision, including fractional seconds when needed.

Indicators use regular-session daily OHLC history with the current session
replaced by its OHLC **through the observation minute**. `days_ago=0` uses this
partial session; a positive value uses completed market sessions. RSI(14) uses
exactly 14 closing prices (13 previous closes and the current price) and mean
gains/losses over those 13 changes. Stochastic defaults to slow D(14,3,3), MACD
to histogram(13,26,9); their components are configurable. ADX uses Wilder
smoothing. Momentum is a point change. Time uses seconds since midnight.
Returns, changes, gap, and reward/risk use percentage points; premium and risk
use account dollars. Leg deltas use the quoted option delta, summed if multiple
legs share the same direction/right. Timestamps are naive New York market time.
Session open and previous close use the first and last available regular-session
underlying snapshots. The inspected development feed runs from 09:31 to 16:00.

Moving-average Boolean templates are `underlying_above_ma(days, ma_type)` and
`ma_comparison(days1, days2, ma_type)`. Supported types are SMA, EMA, TRIMA, and
KAMA. The defaults compare the underlying with 5/10/20-day EMAs and compare
EMA(5) with EMA(10) and EMA(20). These are daily averages: every minute advances
the same completed-session history independently, rather than adding each minute
as another day. EMA uses an SMA seed; TRIMA uses symmetric triangular weights;
KAMA uses 2/30 smoothing and needs one more closing price than its period.

Additional oscillators are Stochastic RSI(14,14,3,3), Williams %R(14), Ultimate
(7,14,28), MFI(14), and Chande momentum(9). Each supports `days_ago`. Stochastic
RSI uses the package's existing exact-price RSI convention, then stochastic
scaling and simple K/D smoothing; the default slow D needs 31 price bars.
Chande uses nine consecutive close changes, requiring ten prices. The Boolean
`macd_above_signal(12,26,9,days_ago)` tests the histogram against zero. Missing
indicator warmup stays unknown rather than becoming a false Boolean value.
See the primary implementations for [Stochastic RSI composition](https://github.com/TA-Lib/ta-lib/blob/main/src/ta_func/ta_STOCHRSI.c),
[Ultimate](https://github.com/TA-Lib/ta-lib/blob/main/src/ta_func/ta_ULTOSC.c),
and [KAMA](https://github.com/TA-Lib/ta-lib/blob/main/src/ta_func/ta_KAMA.c).

MFI requires genuine underlying volume. The Oracle Greeks feed supplies none,
so the default intraday MFI remains unavailable with that source. A custom
`MarketData` source can supply incremental minute `underlying.volume` and
completed-session `daily_history.volume`; current volume is accumulated only
through the observation minute. Missing volume is never replaced with option
volume, a constant, or the current day's finalized total. This follows the
[money-flow calculation's volume requirement](https://github.com/TA-Lib/ta-lib/blob/main/src/ta_func/ta_MFI.c).

`return_pct` and `ror_pct` accept `component: last`, `high`, or `low`. Omitting
it retains the existing `last` behavior. High/low include the entry mark and all
marks through the current observation, with the same slippage and position
accounting as the last return. All three components are exit-only.
`position_bid_ask_spread` is the whole combination's ask minus bid in option
price points, independent of position quantity, and is available at entry/exit.
The default normalization range is 0–10 points.

`position_itm_pct` is exit-only and uses option strikes: calls contribute
`100 * (spot - strike) / strike` and puts contribute
`100 * (strike - spot) / strike`. The feature takes the maximum across legs,
regardless of long/short direction. Positive means at least one option is in the
money; negative means every leg is out of the money. Its default range is
[-10, 10] percentage points. This measures option moneyness rather than P/L.

### Gamma exposure

GEX uses **only the strategy's same-day expiration**, including all available
call/put contracts at each selected strike. Each minute's contract exposure is
`open_interest * gamma * underlying_price**2`, positive for calls and negative
for puts. Open interest joins on the observation's own market date: these are
the morning-published values, without a one-day shift or a future snapshot.
Missing `TDO_OPEN_INTEREST_RAW` contract rows contribute zero and still count
toward the selected number of strikes.

All five continuous templates accept `strikes` (a positive integer) and
`selection` (`near`, `above`, or `below`). `near` selects the closest distinct
strikes by absolute distance to the current underlying, breaking exact ties
toward the lower strike. `above` and `below` are strict, excluding an exactly
at-the-money strike. If fewer strikes exist, all available strikes on that side
are used; an empty side contributes zero. A missing chain minute remains
unavailable, rather than becoming zero exposure.

For aggregate call exposure `C >= 0` and signed put exposure `P <= 0`:

| Template | Value | Normalization range |
| --- | --- | --- |
| `call_gex` | `C` | [0, 100 billion] |
| `put_gex` | `P` | [−100 billion, 0] |
| `net_gex` | `C + P` | [−100 billion, 100 billion] |
| `total_abs_gex` | `C - P` | [0, 200 billion] |
| `gex_ratio` | `C / abs(P)` if `C > abs(P)`, otherwise `P / C` | [−100, 100] |

The ratio is signed and dimensionless: equal nonzero sides give −1; a dominant
call side gives values above 1; a dominant put side gives values below −1.
Call-only and put-only exposure use the positive/negative limiting value and
normalize to 1/0. Both sides zero makes the ratio unavailable. Comparisons use
the unnormalized values, including the one-sided limits; they are never based
on clipped observations.

Each template also has a Boolean `<template>_comparison` variant with
`strikes1`, `selection1`, `strikes2`, and `selection2`, returning whether the
first aggregate is strictly greater. Put comparisons use the signed negative
numbers. All ten templates are available for both entry and exit. Defaults
include each continuous metric at `(50, near)` and each comparison at
`(50, above) > (50, below)`.

```yaml
features:
  nearby_net_gamma:
    template: net_gex
    strikes: 50
    selection: near
  calls_above_exceed_below:
    template: call_gex_comparison
    strikes1: 10
    selection1: above
    strikes2: 10
    selection2: below
```

Scale matters when comparing published GEX: the common
[per-1% formula](https://spotgamma.com/what-is-gex-gamma-exposure/)
uses `gamma * open_interest * 100 * spot**2 * 0.01`. For standard 100-multiplier
contracts, `100 * 0.01 = 1`, giving exactly the formula used here. No extra
multiplier is applied. The package's broad fixed SPXW ranges allow billions of
exposure without fitting normalization to future observations. Amount thresholds
round to one million; the ratio rounds to 0.01. As with other features, values
beyond the configured ranges clip to the endpoints. These are normalization
choices, not theoretical bounds on exposure.

A development-database check on November 13, 2026 at 10:00, 13:00, and 15:00
found 50-nearest-strike SPXW 0DTE call exposure of 12.3–16.0 billion and absolute
put exposure of 24.0–29.5 billion. This supports the fixed ranges above with
room for larger sessions; it does not establish a bound for other dates/symbols.

Offline sources can supply `MarketData.gex` with columns `symbol`, `datetime`,
`strike`, `call_gex`, and `put_gex`, using CSV underlying symbols such as `SPX`
and naive New York minute timestamps. Each row represents one strike's summed
0DTE exposure at that minute. Saved rules preserve the GEX parameters, bounds,
and precision, and replay automatically requests the necessary chain data.
When supplying a caller-owned `OracleMarketDataSource`, enable `load_gex=True`
and set `gex_strikes` to at least the largest basket size in your feature file.
For entry-filter runs, `gex_entry_only=True` loads just the entry snapshot.
The default optimizer/replay source configures these options automatically.

GEX preparation defaults to the vectorized CPU path. An explicit optimizer
`device` or replay `device="cuda"` enables the CUDA basket implementation;
automatic CUDA selection for evolution does not force this one-time preparation
onto the GPU. Both paths share prefix sums and baskets across all selected
features, use float64 for exposure arithmetic, and preserve the same tie rules.
The resulting normalized feature tensors are transferred once for evolution.

On the development RTX 3090/PyTorch 2.15 setup, full preparation of all ten
default GEX features over 3,900 minutes and 101 strikes took a warm median of
202 ms on CPU versus 233 ms on CUDA, including transfers and CPU frame work.
At 201 strikes it took 496 ms versus 745 ms. This supports the CPU preparation
default; candidate evaluation still uses CUDA when selected. Reproduce with
`python -m benchmarks.benchmark_gex --device cpu` and `--device cuda`.
The [raw benchmark records](../../benchmarks/results/gex_rtx3090.json) include
individual samples and source hashes.

The bounded Oracle query's warm medians were 7.1 ms for one entry snapshot
(100 rows) and 331 ms for 180 minutes (18,000 rows). A real-chain check compared
600 side exposures against 2,034 raw contracts, agreeing within relative
`1e-12`. The [Oracle validation record](../../benchmarks/results/gex_oracle.json)
retains these timings. These measurements exclude connection setup and other
loader queries; GEX preparation timings exclude database reads.

### Event calendars

`event_day(event_type, days)` shifts the observation date by `days` NYSE market
sessions and checks whether the target date is an event. Offsets must be integers
in [-10, 10]: negative looks behind, positive ahead, and zero means today. Weekends
and NYSE holidays never count as sessions, including across year boundaries.
Actual economic releases on a closed market day are not moved to another day.

Defaults include all 13 event types at offset zero. FOMC means the scheduled
meeting's final policy-decision day. Consumer Sentiment includes Michigan's
preliminary and final releases; PMI means the US ISM manufacturing/services
reports. Monthly Expiration is the third Friday, Triple Witching is its quarterly
subset, and First Weekly is the first Friday options expiration each month.
Expiration holidays roll to the preceding market session. End of Month and End
of Quarter mean the final market session in their respective periods.

Published dates come from the [Federal Reserve](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm),
[BLS calendars](https://www.bls.gov/schedule/),
[BEA](https://www.bea.gov/news/schedule/full),
[ISM](https://www.ismworld.org/supply-management-news-and-reports/reports/rob-report-calendar),
and [Michigan release-date documents](https://data.sca.isr.umich.edu/technical-docs.php).
Yearly CSVs live under `DATA_FOLDER/cache/strategy_optimization/events/<event>/<year>.csv`.
They include complete-year coverage metadata, source URLs, and a fetch timestamp;
warm caches are reused and refresh after a year, rather than every day. Event
dates and flags are prepared once before trade-minute feature calculation and
never fetched from the objective function.

When an agency page is unavailable, recent BLS/BEA dates can come from the
[Fed's published release calendar](https://fred.stlouisfed.org/releases/calendar).
Older BLS/BEA fallbacks use [ALFRED release-date archives](https://alfred.stlouisfed.org/release/downloaddates?ff=txt&rid=10):
these can include benchmark/revision releases, and ALFRED may use first data
availability when the publisher supplied no release date. They therefore have
broader coverage than a regular monthly-news calendar; cache provenance retains
the actual source. Historical ISM dates can also come from
[ISM's own press-release archive](https://www.prnewswire.com/news/institute-for-supply-management/),
with a complete-year [recorded-calendar fallback](https://makkler.com/labs/economic-calendar/us-ism-manufacturing).
Monthly PMI fallbacks must cover all twelve release months; dates are not
inferred from a weekday rule.

The loader validates coverage before caching: blocked or incomplete sources raise
an error instead of silently treating missing dates as no events. A completed
year can also be supplied using `EventCalendar.store(EventYear(...))` with explicit
provenance; these classes are exported from `ifera.strategy_optimization`.
Cached schedules reflect their published source at fetch time; they
do not reconstruct historical vintages of postponement announcements.

## Missing daily history

When Oracle lacks a complete historical session needed for indicator lookback,
the loader downloads daily OHLC with `yfinance`. It checks NYSE market dates and
early closes: the ThetaData feed normally has 390 snapshots from 09:31 through
16:00, or 210 through 13:00 on half days. Complete Oracle sessions remain the
preferred source. Only absent or incomplete historical sessions are downloaded,
batched by underlying; SPX maps to Yahoo's S&P 500 price index, `^GSPC`.

Downloaded bars are cached in
`DATA_FOLDER/cache/strategy_optimization/daily/<underlying>.csv`, for example
`data/cache/strategy_optimization/daily/SPX.csv`. Each CSV includes the underlying,
Yahoo ticker, and price-basis version alongside date and OHLC. Subsequent runs
reuse cached dates without contacting Yahoo; incremental requests retain existing
rows, and cache files are replaced atomically. Invalid or incompatible caches
raise an explicit error rather than mixing price bases.

The fallback preserves nominal, as-traded price units. Yahoo's
[`auto_adjust=False` OHLC is still split-adjusted](https://ranaroussi.github.io/yfinance/advanced/price_adjustment.html),
so the downloader includes subsequent split events through the present and undoes
their effect on earlier prices. This includes splits after the requested history
window and reverse splits; the split's effective date is already in its new
price units. Dividend adjustment is disabled and `Adj Close` is not used. The
cache stores the converted nominal bars and never adjusts them a second time.

From the contemporaneous underlying prices described by
[ThetaData's Greeks documentation](https://thetadata.net/docs/operations/option_history_greeks_all.html),
we infer that nominal prices are the compatible historical basis. This does not
make the two vendors' observations identical: ThetaData may sample
bid/ask midpoints, while Yahoo supplies daily trade OHLC. Prices are not rescaled
to conceal those differences.

Daily fallback bars only feed completed-session history and previous close.
Entry/exit minute prices and current-day partial OHLC still come from Oracle;
finalized daily bars never supply a current day's high, low, close, or fabricated
minute observations. Missing option quotes and required trade-minute prices
continue to raise errors. Current or future daily sessions are not cached.

The default facade skips Yahoo completion when the selected features need no
daily history. `OracleMarketDataSource(fill_daily_history=False)` disables it
explicitly for direct loader calls. Custom market-data sources skip Yahoo
completion and can provide replacement bars using `MarketData.daily_history`.
Event features use their separate yearly cache even with a custom market-data
source; populate that cache or select features without events for an offline run.

## Metrics and execution

Custom metrics receive a PyTorch tensor `(candidates, market_days)` in **percent**
RoR, including zero for no-trade sessions. They must return a finite floating
`(candidates,)` tensor on the input device, independently of candidate ordering
or batch size. Values are clamped to at least `1e-6`.

The built-in metrics add 1 and clamp positive:

- `annualized_return`: `sum(RoR%) * 252 / market_days`.
- `sortino`: annualized return divided by annualized downside RMS deviation.
- `return_over_add`: annualized return divided by percentage RMS drawdown,
  reusing allocation's ADD implementation.
- `return_over_add_diff` divides annualized return by the RMS gap below
  peak cumulative profit, assuming a fixed amount of risk per trade.

For Sortino and return/ADD, negative numerators are left undivided. A tiny
denominator floor keeps no-downside results finite. Compounded equity treats
losses of at least 100% as absorbing bankruptcy; arithmetic metrics retain
actual losses, including slippage beyond original risk. Statistics reuse the
allocation package. Metrics expose an `annualization_periods` keyword for use
with `functools.partial` if needed.

Use `return_over_add_with_limit` to ignore differences in ADD below a chosen
limit and sharply penalize candidates exceeding it:

```python
from ifera.strategy_optimization import return_over_add_with_limit

metric = return_over_add_with_limit(add_limit=10.0, penalty_multiplier=10.0)
# Pass metric=metric to optimize_strategy_from_csv(...).
```

This factory returns a callable accepting only the daily-return tensor.
`add_limit` is a finite positive number in **percentage points**: `10.0` means
10% ADD. `penalty_multiplier` must be finite and at least one. The denominator
is the limit when `abs(ADD%) <= add_limit`; otherwise it is
`abs(ADD%) * penalty_multiplier`. Equality stays unpenalized. With the example
above, 5% and 10% ADD both use denominator 10, while 10.1% ADD uses 101.
The metric retains `return_over_add`'s undivided negative numerators, +1 shift,
positive objective floor, compounded-equity accounting, and input dtype/device.
An optional `annualization_periods=252` is captured by the factory. It can also
be passed directly into `with_scarcity_penalty`.

### Difference-based ADD

Use either callable as `metric` in the strike or evolutionary optimizer.

```python
from ifera.strategy_optimization import (
    return_over_add_diff,
    return_over_add_diff_with_limit,
)

base_metric = return_over_add_diff
limited_metric = return_over_add_diff_with_limit(add_limit=12.5)
```

Both accumulate the daily inputs starting at zero. Each day's gap equals
the highest cumulative profit so far, including the initial zero, minus
current cumulative profit. Idle days below a peak repeat the gap. A loss of
`-100` costs one unit of trade risk (1R). Gaps can exceed 1R, and subsequent
profits can close them. For example, `[20, -10, 0, 10]` yields cumulative
profits `[20, 10, 10, 20]` and gaps `[0, 10, 10, 0]`.

For nonnegative annualized return `A`, the score is
`1 + A / max(RMS(gaps), floor)`. The base floor is `1e-6`. The limited
factory takes a positive finite floor in the same units as the returns,
where `100` means 1R. Above the floor, it uses the actual RMS without a
penalty multiplier. Both versions leave negative numerators undivided,
add one and clamp positive. Both accept `annualization_periods=252`.

With a 10% drawdown budget and an 80% allocation cap, a fixed-risk sizing
estimate gives `add_limit = 100 * 0.10 / 0.80 = 12.5` (0.125R). This floor
limits the reward for very low drawdown. The allocator still checks the
portfolio's compounded drawdown constraint.

### Scarcity penalty

Use `with_scarcity_penalty` to discourage metrics based on too few trades:

```python
from ifera.strategy_optimization import return_over_add, with_scarcity_penalty

metric = with_scarcity_penalty(
    return_over_add, lower_threshold=0.1, upper_threshold=0.4
)
# Pass metric=metric to optimize_strategy_from_csv(...).
```

The wrapper evaluates the child metric once, then calculates the fraction of
market days with nonzero returns, counting both gains and losses. Below the
lower threshold it returns `1e-6`; at or above the upper threshold it preserves
the child score. Between them, it multiplies by
`sqrt(1e-6 + (1 - 1e-6) * (frequency - lower) / (upper - lower))`.
Thresholds must satisfy `0 <= lower < upper <= 1`. At the lower threshold the
factor is `sqrt(1e-6)`, as distinct from the hard cutoff below it. The optimizer
applies its usual objective floor after the wrapper. With only daily returns
as input, breakeven trades cannot be distinguished from no-trade days and count
as inactive for this penalty.

## Final rule simplification

Strategy optimization always enables `simplify=True`, including when
`optimizer_parameters` requests `simplify=False`. The standalone
`EvolutionaryDNFOptimizer` keeps its default of `simplify=False`.

After the final generation, the optimizer rounds the winning thresholds to
their configured grids. Each trial removes one feature's lower or upper bound
from every active conjunction, even when the thresholds differ. In combined
mode this includes both entry and exit clauses. Lower bounds reset to 0 and
upper bounds to 1 in normalized units. Boolean true and false are separate
restrictions.

The optimizer scores one trial per distinct restriction and accepts the best
removal only if fitness strictly improves. It repeats until no removal improves
fitness. Clause positions, activation flags, and inactive bounds stay unchanged.
Removing a clause's final restriction leaves an active `TRUE` clause.

Each trial uses the same metric, rounded rule evaluation, and fitness penalties
as evolution, including `missing_exit_only_penalty`. Removing a restriction can
improve penalized fitness while reducing the raw objective. A redundant
restriction stays in place if removing it leaves fitness unchanged.
Conditions, exported trades, allocation, and statistics all use the refined
winner.

`objective_history` and `fitness_history` retain `generations + 1` points. The
final point is replaced with the refined winner's objective and fitness; earlier
points describe the generation callbacks. The objective graph may consequently
fall at its last point while fitness improves. The optimizer result exposes
`simplification_steps` for accepted removals and `simplification_evaluations` for
scored trials. Each removal counts as one step regardless of how many clauses
it changes. Total `evaluations` includes these additional trials.

## Final capital allocation and reporting

After selecting the winning strategy, the optimizer calls the existing capital
allocation engine with that strategy as a single-strategy portfolio. Settings are
`alpha=0`, `grid_increment=0.001`, `bootstrap_on=False`, `refinement_runs=0`, and
`ADD_limit=-0.1`. This calculation runs once and uses the full original market
calendar, including sessions excluded by the entry filter.

The printed report includes the chosen capital fraction. `result.allocation`
stores that fraction; `result.statistics` and `result.daily_results["combined_return"]`
describe the funded portfolio. The daily frame's `strategy_return` column retains
unallocated fractional trade returns, with nulls on no-trade days. An all-cash
allocation has zero active days and flat equity.

Evolutionary objectives continue to receive percentage RoR on original trade
risk. The optimized CSV retains the winning trades' original-schema P/L and
RoR accounting, including recalculated early exits. Capital allocation changes
the final portfolio report and daily equity path.

Oracle loading uses the inspected 21c schema and fixed SQL in
[`_oracle_queries.py`](_oracle_queries.py). A load executes two bulk queries,
plus one conditional bulk GEX query when selected features require it,
independent of the number of trades or underlying symbols. Queries join
`OPT_SYMBOL` to map CSV symbols to option roots, including SPX to SPXW.

Underlying history uses provider sessions from `OPT_MARKET_DATE_MV` and one
positive `UNDERLYING_PRICE` observation per minute from
`TDO_GREEKS_ALL_1M_RAW`. The spot price is repeated across option contracts, so
an indexed lookup with a stop-key avoids scanning and averaging those copies.
Option data is loaded for all requested legs together, generating only their
entry-to-close minutes and using the full primary key
`(SYMBOL, DATETIME, EXP_DATE, STRIKE, RIGHT)` for exact contract lookups. Bid, ask,
and delta come from the same row; midpoint is `(bid + ask) / 2`.

The GEX query uses the same minute/expiration keys and joins daily open interest
on its full indexed key `(SYMBOL, T_DATE, EXP_DATE, STRIKE, RIGHT)`. It retains
only the nearest requested number of strikes on each side, plus any ATM strike,
so a custom small feature set does not transfer an entire option chain.

Requests are passed as bound JSON in temporary CLOBs, including documents larger
than 32 KB. SQLAlchemy manages the connection. Underlying and trade-leg queries
fetch 8,192 rows per batch with 8,193-row prefetching. Internally created engines
fetch GEX as native Arrow batches of 8,192 rows, importing its numeric fields as
Float64. Caller-supplied engines retain row fetching and their output handlers.
The Arrow path requires python-oracledb 3.4.1 or later: the
[release notes](https://python-oracledb.readthedocs.io/en/v3.4.1/release_notes.html)
cover stable Arrow support and timestamp fixes, and the
[DataFrame documentation](https://python-oracledb.readthedocs.io/en/v3.4.1/user_guide/dataframes.html)
explains its numeric mapping and output-handler behavior.
The loader does not inspect catalogs, reflect tables, select sources, or execute
SQL per trade. Schema changes require an explicit update to the static queries.

Feature and price preparation runs once before evolution; GEX aggregates share
their selected strike baskets and can use the chosen CPU/CUDA device.
Candidate evaluation uses
PyTorch on the selected device, with bounded candidate and observation chunks;
no database queries occur inside evolution. `observation_batch_size` limits
minute workspaces, and `objective_batch_size` limits candidate workspaces.

Optimization and reported performance use the supplied data in sample. Use a
separate date range to assess the resulting rules out of sample.

## Preprocessing benchmarks

Run the complete CSV-loading, Oracle-loading, and feature-preparation path
without starting evolution:

```bash
conda activate torch
python -m benchmarks.benchmark_strategy_preparation \
  --label local-baseline --verbose \
  --save-market /tmp/strategy-market --write-reference /tmp/strategy-reference \
  --output /tmp/strategy-preparation.json
```

Defaults match the preprocessing workload in `test_tmp2.py`: `pf_005_exp`,
`AftPC2_raw`, combined mode, all default features, a January 2023 start, and
0.05 whole-combination exit slippage. The benchmark intercepts `_evolve` at
entry, before constructing an evolutionary optimizer. Generation counts and
population sizes therefore cannot accidentally start a long optimization.
Imports, snapshot writes, reference comparisons, and the final transfer of
prepared tensors to the evolutionary optimizer's device are outside the timer.

To isolate CPU preparation while keeping identical market data:

```bash
python -m benchmarks.benchmark_strategy_preparation \
  --stage prepare --market-cache /tmp/strategy-market \
  --reference /tmp/strategy-reference --label local-preparation --verbose \
  --output /tmp/strategy-preparation.json
```

Snapshots use typed Arrow IPC frames and non-pickled NumPy arrays. Keep the
same source CSV, feature definitions, and date window for reference comparisons.
The check covers feature values and order, missing values, category masks,
trade/day mappings, RoR, and exit-accounting rows. The market snapshot is a
benchmark fixture; ordinary optimization continues to load its current data.

JSON records include stage wall times and call counts, query row counts,
versions, source hashes, and reference equality results. Stage timings are
inclusive: a parent already contains its children and must not be added to
them. Oracle execution includes driver prefetch; subsequent fetch timings
include network and remaining server work. Use `--profile /tmp/preparation.prof`
for an optional cProfile report, and keep profiling out of primary timings.

The measured default workload has 960 trades, 172,800 observations, and
17,078,042 per-strike GEX rows. Final complete live validation gave:

| Stage | Baseline (seconds) | Current, 16 threads | Current, 4 threads |
| --- | ---: | ---: | ---: |
| Complete preprocessing | 777.505 | 128.876 | 114.356 |
| Market loading | 648.336 | 89.789 | 92.992 |
| Feature and observation preparation | 128.657 | 38.615 | 21.058 |
| GEX loading, included in market loading | 609.910 | 64.275 | 66.591 |

The default 16-thread run was about 6.0 times faster than baseline; optional
four-thread tuning gave about 6.8 times. Both final runs used identical
production source hashes, preserved all eight prepared tensors and exit
accounting exactly, and stopped before constructing an evolutionary optimizer.
These complete timings also include Oracle execution/cache variation:
underlying loading took 19.480 and 20.228 seconds in the final runs, compared
with 3.866 seconds in the earlier four-thread row-fetch control. The isolated
GEX client savings described below were measured separately.

Each change was measured separately before the complete validation. Sharing
indicator input arrays across each feature build reduced feature calculation
from 63.6 to 12.9 seconds and preparation from 128.7 to 79.9 seconds, with
exact tensor and exit-accounting equality.
Restricting each trade's minute join to its own session reduced preparation
further to 71.0 seconds. Preparing signed combination marks across all trades
reduced preparation from 71.006 to 53.399 seconds; combination aggregation
itself fell from 13.419 to 0.138 seconds, with exact baseline outputs. Checking
whether GEX rows are already sorted and unique avoids redundant grouping and
sorting for canonical input. This reduced GEX preparation from 15.795 to
4.006 seconds and total preparation from 53.399 to 41.817 seconds. All eight
prepared tensors remained exactly equal, as did exit accounting; noncanonical
data retains the existing fallback. The
[GEX stage profile](../../benchmarks/results/gex_prefix_stages.json) identifies
the redundant work; its profiling timings are separate from these unprofiled
measurements.

The direct call/put GEX query rewrite reduced its full load from 609.9 to
465.9 seconds; the corresponding complete preprocessing run took 570.3 seconds
and retained exact baseline outputs. Subsequent query and driver changes are
included in the final results above.

Query changes are also tested on the same 20 trades spanning the complete date
range, with repeated timings and exact returned-frame comparisons. Ordered
strike-range scans with stop keys improved the direct-pivot query by 18.5% in
that cohort. Removing final database ordering and moving open-interest reads
before Greek reads were neutral or slower and were left out. Disabling
SQLAlchemy's Decimal coercion reduced cohort client fetching and conversion
from 1.553 to 0.500 seconds, with identical canonical Float64 data.

The retained SQL plan keeps primary-key and nested-loop guards for Greek
lookups while allowing Oracle to choose open-interest joins and parallelism.
Its cohort median fell from 3.354 to 1.318 seconds, with exact returned-frame
equality. Oracle selected degree of parallelism 16 rather than the serial
control. Broader and narrower variants that removed Greek lookup guards were
rejected after fresh connections produced unstable full-scan plans.
`DYNAMIC_SAMPLING(11)` timed out and was rejected; no `CARDINALITY` hint was
added.

Final hint-removal trials left the underlying and option queries unchanged.
The underlying query's warm median increased from 3.65 to 6.66 seconds. The
option query changed from 5.48 to 5.31 seconds with the same serial plan,
which was treated as timing noise rather than a demonstrated improvement.

After disabling Decimal coercion, the initial Arrow-fetch trial on the serial
query improved cohort total time by only 2.3% and was rejected. Once the faster
SQL made fetching/conversion a larger share of query time, repeating the
paired cohort trial showed a 10.2% total improvement with exact frame equality.

A complete prototype using Arrow for all queries reduced GEX loading from
79.811 to 65.421 seconds. GEX fetching plus conversion/setup fell from 24.049
to 14.644 seconds. All eight tensors and exit accounting remained exact.
Underlying execution varied from 3.228 to 19.400 seconds, however, inflating
the prototype's complete preprocessing time to 112.507 seconds versus
111.571 seconds for the four-thread row-fetch control.

The adopted path therefore uses Arrow only for the internally owned engine's
fixed GEX query. Underlying and option quotes retain row fetching, and external
engines retain their row output handlers for every query. Connections without
the Arrow API also retain the row path. Whole-run measurements and warm query
cohorts are recorded separately; database/OS cache state and Oracle's selected
parallelism can affect absolute timings.

Polars thread count is an optional process startup setting. On this workload,
cached preparation took 41.817 seconds with the default 16 threads and 22.094
seconds with four. One thread took 21.336 seconds overall, but its GEX stage
took 6.676 seconds versus 4.210 seconds with four threads, so four provided a
balance between the different stages. Set the environment variable before
Python starts, for example:

```bash
POLARS_MAX_THREADS=4 python -m benchmarks.benchmark_strategy_preparation \
  --label four-threads --verbose --output /tmp/strategy-preparation.json
```

Choose the setting for your workload; the package leaves global thread
configuration to the caller. The complete live-run table above includes both
the default thread count and this optional tuning; the cached comparison
isolates preparation from database variability.

Iteration stopped when the remaining low-risk CPU changes had small estimated
upper bounds and further query variants were neutral, slower, or unstable.
For example, profiling put total per-feature normalization at an estimated
upper bound of about 1.6 seconds over the full workload; batching could save
only part of that cost. These potential gains did not justify further changes.

The [raw preprocessing records](../../benchmarks/results/strategy_preparation.json)
retain the individual measurements. The
[SQL control records](../../benchmarks/results/strategy_preparation_sql.json),
[follow-up query trials](../../benchmarks/results/strategy_preparation_sql_followups.json),
[SQL planning trials](../../benchmarks/results/strategy_preparation_sql_planning.json),
[SQL variants](../../benchmarks/results/strategy_preparation_sql_variants.json),
[underlying/option query trials](../../benchmarks/results/strategy_preparation_underlying_options.json),
[Decimal coercion trial](../../benchmarks/results/strategy_preparation_decimal.json),
[initial Arrow fetch records](../../benchmarks/results/strategy_preparation_arrow.json),
[initial Arrow summary](../../benchmarks/results/strategy_preparation_arrow_summary.json),
[hybrid-query Arrow records](../../benchmarks/results/strategy_preparation_arrow_hybrid.json),
[hybrid-query Arrow summary](../../benchmarks/results/strategy_preparation_arrow_hybrid_summary.json),
and [complete Arrow prototype](../../benchmarks/results/strategy_preparation_arrow_full.json)
retain rejected variants as well as accepted changes.

## Fast custom metrics on CUDA

Reduce along the market-day dimension and score every candidate in the batch
together. Avoid Python loops over candidates or days. Keep arithmetic, temporary
tensors, and results on the input device and dtype; use `returns.new_tensor(...)`
when a tensor constant is needed. Calls such as `.item()`, `float(tensor)`,
`.cpu()`, or `.numpy()` inside the arithmetic path force synchronization or data
transfers and can dominate a small metric's runtime.

Each candidate's result must depend only on its own return series. Avoid
normalizing across candidates, random sampling, mutable counters, input mutation,
or retaining input tensors between calls. Evolution changes candidate ordering
and batch sizes, so these patterns can change the selected strategy as well as
reduce performance.

For a metric with many small tensor operations, compile a pure arithmetic helper
once and reuse it. Keep Python validation and error raising outside that helper.
For example, this metric computes annualized arithmetic return plus 1:

```python
import torch


def _score(returns: torch.Tensor) -> torch.Tensor:
    return (1.0 + 252.0 * returns.mean(dim=1)).clamp_min(1e-6)


# Compilation is lazy; reuse this callable across generations and batches.
_cuda_score = torch.compile(_score, dynamic=True)


def custom_metric(returns: torch.Tensor) -> torch.Tensor:
    if returns.ndim != 2 or min(returns.shape) == 0:
        raise ValueError("Expected a nonempty (candidates, market_days) tensor")
    if not returns.is_floating_point():
        raise TypeError("Returns must be floating point")
    if not bool(torch.isfinite(returns).all()):
        raise ValueError("Returns must be finite")
    return _cuda_score(returns) if returns.is_cuda else _score(returns)
```

The explicit finite check synchronizes CUDA. The public built-in metrics retain
these checks deliberately so invalid input raises a useful Python exception.
Built-ins fuse the finite-value reduction with compiled arithmetic, then inspect
a scalar validity flag outside compilation. Custom metrics can use this pattern
when a separate validation scan is a measurable cost.
When designing a trusted internal path, validate invariant data once before the
repeated arithmetic; retain validation at public boundaries. Keep the helper
graph friendly, with no tensor-dependent Python conditions. The default
`fullgraph=False` permits eager fallback if a compiler cache limit is reached;
`fullgraph=True` can help diagnose graph breaks during development. Replacing
public validation with a device assertion can leave the CUDA context unusable
after invalid input.

Compilation adds a potentially substantial first-call cost and may specialize
on shape, dtype, device, or layout. `dynamic=True` allows varying dimensions, but
guards and layout changes can still trigger another compilation. Warm the shapes
used in the run, cache the compiled callable, and measure compilation separately
from repeated execution. Compiling an already small metric is not always faster;
compare complete objective evaluation as well as the metric itself.

Use a CPU wall-clock timer with `torch.cuda.synchronize()` immediately before
starting and after the measured calls. Warm up first, repeat measurements, and
compare medians for the same inputs and batch sizes. Include validation and any
required transfers when measuring the public metric, since they remain part of
its actual cost.

## Measured CUDA performance

Benchmarks used an RTX 3090, PyTorch 2.15, and CUDA 13.2 in the `torch` conda
environment. The fixed synthetic combined-mode workload has 960 trades, 970
market days, 179 exit observations per trade, 25 features, eight conjunctions,
and candidate batches of 32. Evolution uses 128 candidates for three generations
with progress rendering disabled. Inputs are already on the GPU; timings exclude
Oracle reads, CPU preparation, final allocation, plotting, and CSV export.
These historical measurements preceded final rule simplification; the current
evolution stage also scores its final simplification trials.
These recorded measurements predate threshold granularity and the expanded
feature defaults; the raw records'
source hashes identify the exact implementations measured.

Each retained change was measured before the next change. Warm wall-clock
medians, in milliseconds, progressed as follows:

| Change | Evaluate 32 candidates | Three generations, annualized return |
| --- | ---: | ---: |
| Original implementation; 512-observation chunks | 151.75 | 2,469.33 |
| Compile feature matching | 110.39 | 1,885.89 |
| Increase observation chunks to 32,768 | 5.49 | 146.95 |
| Put reduced dimensions next to each other | 4.73 | 114.18 |
| Final implementation, including metric and validation fusion | 4.87 | 113.99 |

The final baseline recheck measured 174.13 ms for evaluation and 2,641.01 ms for
evolution. Against that recheck, the final implementation is **35.75×** and
**23.17×** faster respectively. Both use nine samples, with five evaluator calls
or two evolution calls per sample. The Windows GPU driver, changing clocks, and
other users of the shared GPU introduce noise; intermediate best timings should
not be interpreted as additional independent gains.

For metrics alone on `(1024, 970)` return tensors, fusing arithmetic and validity
checks reduced annualized return from 0.4125 to 0.3182 ms, Sortino from 1.3953 to
0.2882 ms, and return/ADD from 0.7788 to 0.2669 ms. Public finite-input checks and
Python exceptions remain in place.

The chunk sweep measured 5.49 ms at 32,768 observations, 5.70 ms at 65,536, and
7.10 ms with the whole exit series together. Defaults are therefore 32,768 on
CUDA and 512 on CPU; `observation_batch_size` overrides either. Larger chunks
trade launch overhead for memory: extra peak PyTorch allocations in the final
evaluator recheck were about 18.1 MiB, versus 5.7 MiB for the original chunks.
Deferring history collection and caching observation indices provided no consistent improvement
and were reverted. The index-cache trial measured 5.42 versus 5.20 ms for
evaluation and 132.86 versus 127.81 ms for evolution; the history trial measured
174.47 versus 158.96 ms for its evolution control.

Compiled predicates and metrics add startup cost. The final first invocation took
3.084 seconds for evaluation and 3.623 seconds for evolution. An existing on-disk
compiler cache may be reused, so these are first-call measurements rather than
strict cold-cache measurements. Shape variants can compile again; reaching a
compiler cache limit permits eager fallback. Warm timings synchronize CUDA
before and after every measured sample. The
[raw records](../../benchmarks/results/strategy_optimizer_rtx3090.json) retain
configuration, source hashes, seeds, every timing sample, result summaries, and
peak allocated memory, including reverted experiments.

Run from the repository root in the `torch` environment:

```bash
conda activate torch
python -m benchmarks.benchmark_strategy_optimization \
  --stage evaluator --label local-evaluator --device cuda \
  --observation-batch-size 32768 --repeats 9 --iterations 5 \
  --output benchmark-results/strategy-optimization.json
python -m benchmarks.benchmark_strategy_optimization \
  --stage evolution --label local-evolution --device cuda \
  --observation-batch-size 32768 --repeats 9 --iterations 2 \
  --output benchmark-results/strategy-optimization.json
python -m benchmarks.benchmark_strategy_optimization \
  --stage metrics --metric return_over_add --label local-metric --device cuda \
  --iterations 20 --output benchmark-results/strategy-optimization.json
```

Use `--profile /tmp/strategy-optimization-trace.json` to export a profiler trace
after timing; profiling itself is excluded from the samples.
