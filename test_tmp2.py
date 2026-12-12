import os

os.environ["IFERA_DB_USER"] = "iferaro"
os.environ["IFERA_DB_PASSWORD"] = "iferaro"
os.environ["IFERA_DSN"] = "IFERA1"
os.environ["TRITON_DEFAULT_FP_FUSION"] = "0"

from datetime import date
import torch

from ifera.strategy_optimization import (
    optimize_strategy_from_csv,
    return_over_add,
    return_over_add_with_limit,
    annualized_return,
    sortino,
    sharpe,
    with_scarcity_penalty,
    optimize_strike_selection_from_csv
)

torch._dynamo.config.capture_scalar_outputs = True

# metric = with_scarcity_penalty(annualized_return, 0.2, 0.35)
# _cuda_metric = torch.compile(metric, dynamic=True)

# result = optimize_strategy_from_csv(
#     "pf_005_exp",
#     "AftPC2_raw",
#     mode="combined",  # entry_filter, early_exit, or combined
#     metric=_cuda_metric,
#     optimizer_parameters={
#         "max_conjunctions": 6,
#         "max_population": 2**12,
#         "generations": 2000,
#         "crossover_rate": 1.0,
#         "fine_grained_crossover_probability": 1.0,
#         "survival_rate": 0.5,
#         "boolean_complexity_penalty": 0.01,
#         "continuous_complexity_penalty": 0.02,
#         "mutation_rate": 0.02,
#         "fixed_active_conjunctions": True,
#         "initial_atom_probability": 0.1
#     },
#     exit_slippage=0.05,
#     start_date=date(2023, 1, 1),
#     # end_date=date(2026, 11, 12),
#     # features_file="my_features.yaml",
#     # output_csv="optimized.csv",
# )

# print(result.conditions)
# print(result.statistics)

# metric = return_over_add_with_limit(0.1, 1000.0)
# _cuda_metric = torch.compile(metric, dynamic=True)

result = optimize_strike_selection_from_csv(
    "pf_006",
    "Downshift_dt39_10.csv",
    config_file = "data/results/portfolios/pf_006/strike_grid_test.yaml",
    metric = return_over_add,
    max_mid_price = 50.0,
    max_invalid_fraction = 0.1,
    max_bid_ask_spread = 1.0,
    entry_slippage = 0.05,
    stop_loss_slippage = 0.05,
    max_win_rate = 0.95,
    output_csv = "data/results/portfolios/pf_006/optimized.csv"
)

print(result)
print("\n".join([f"{c}" for c in result.winning_configurations]))
