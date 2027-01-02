# ifera

Strategy entry filters and early-exit conditions can be evolved with
[`ifera.strategy_optimization`](ifera/strategy_optimization/README.md), using
Oracle minute data and the existing evolutionary DNF engine.

## Bootstrapping portfolio drawdown

Both CSV entry points in [`ifera.allocation`](ifera/allocation) accept the
same sampling options. Bootstrapping remains off by default. Enabling it
without specifying a method keeps the existing independent-day sampling.

| `bootstrap_method` | Sampling with replacement | `bootstrap_block_size` |
|---|---|---|
| `"iid"` | Draw individual sessions independently | Omit or use 1 |
| `"calendar_week"` | Start at a randomly selected calendar week and keep consecutive weeks in order | Number of weeks, default 1 |
| `"stationary"` | Start at a random session and restart with probability `1 / bootstrap_block_size` each subsequent session | Mean number of sessions, default 5 |

```python
from ifera.allocation import (
    find_optimal_capital_allocation_from_csv,
    walk_forward_capital_allocation_from_csv,
)

options = dict(
    alpha=0.0,
    grid_increment=0.2,
    bootstrap_on=True,
    bootstrap_method="calendar_week",
    bootstrap_block_size=2,
    bootstrap_runs=4096,
    bootstrap_length=512,
    percentile=10,
    ADD_limit=-0.10,
    max_total_allocation=0.8,
    show_plot=False,
)
result = find_optimal_capital_allocation_from_csv("my_portfolio", **options)
walk = walk_forward_capital_allocation_from_csv(
    "my_portfolio", training_weeks=52, embargo_weeks=1, simulation_weeks=4, **options
)
```

Calendar weeks start on Monday and retain the observed sessions in partial
and holiday-shortened weeks. Both block methods wrap at the end of the
available history. Every path contains exactly `bootstrap_length` sessions,
including idle days. Drawdown carries across block boundaries. All strategies
and candidates share the same sampled dates. Walk-forward sampling stays
within each training window and leaves the simulation in chronological order.
