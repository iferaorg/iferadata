import os

os.environ["IFERA_DB_USER"] = "iferaro"
os.environ["IFERA_DB_PASSWORD"] = "iferaro"
os.environ["IFERA_DSN"] = "IFERA1"
os.environ["TRITON_DEFAULT_FP_FUSION"] = "0"

from datetime import date
import torch

torch.compiler.set_stance("default")

from ifera.strategy_optimization import (
    optimize_strategy_from_csv,
    return_over_add,
    return_over_add_with_limit,
    annualized_return,
    sortino,
    sharpe,
    with_scarcity_penalty,
    optimize_strike_selection_from_csv,
    optimize_iterative_strategy_from_csv,
    StrikeGridConfiguration,
    StrikeMethod,
    evaluate_strike_selection_from_csv,    
)

torch._dynamo.config.capture_scalar_outputs = True

# metric = with_scarcity_penalty(return_over_add, 0.2, 0.40)
# _cuda_metric = torch.compile(metric, dynamic=True)

# result = optimize_strategy_from_csv(
#     "pf_005_exp",
#     "AftPC2_raw",
#     mode="entry_filter",  # entry_filter, early_exit, or combined
#     metric=_cuda_metric,
#     optimizer_parameters={
#         "max_conjunctions": 3,
#         "max_population": 2**10,
#         "generations": 20000,
#         "crossover_rate": 1.0,
#         "fine_grained_crossover_probability": 1.0,
#         "survival_rate": 0.5,
#         "boolean_complexity_penalty": 0.1,
#         "continuous_complexity_penalty": 0.2,
#         "complexity_penalty_percentage": 50.0,
#         "mutation_rate": 0.02,
#         "fixed_active_conjunctions": True,
#         "initial_atom_probability": 0.05,
#         "simplify": True,
#         "missing_exit_only_penalty": 1000.0,
#     },
#     exit_slippage=0.05,
#     start_date=date(2023, 1, 1),
#     # end_date=date(2026, 11, 12),
#     features_file="data/results/portfolios/pf_006/my_features.yaml",
#     # output_csv="optimized.csv",
# )

# print(result.conditions)
# print(result.statistics)

# metric = return_over_add_with_limit(1.0, 1.0)
metric = return_over_add_with_limit(10.0, 1.0)
_cuda_metric = torch.compile(metric, dynamic=True)

_cuda_metric = annualized_return

portfolio = "pf_004_exp"
strategy_file = "ORB60_high_W40_ST-12 v01.csv"

result = optimize_strike_selection_from_csv(
    portfolio,
    strategy_file,
    config_file = "data/results/portfolios/pf_006/strike_grid_test.yaml",
    metric = _cuda_metric,
    max_risk = 5000.0,
    max_invalid_fraction = 0.1,
    max_bid_ask_spread = 1.0,
    entry_slippage = 0.05,
    stop_loss_slippage = 0.05,
    max_win_rate = 0.95,
    output_csv = "data/results/portfolios/pf_006/optimized.csv",
    fees_per_leg = 0.8,
    ignore_fees_for_output = True,
    start_date = date(2025, 1, 1)
)

print(result)
print("\n".join([f"{c}" for c in result.winning_configurations]))

print("Baseline score:")
score = evaluate_strike_selection_from_csv(
    portfolio,
    strategy_file,
    StrikeGridConfiguration(first_leg=StrikeMethod("delta", 0.39), second_leg=StrikeMethod("offset", 10), stop_loss=None, profit_target=None),
    metric = _cuda_metric,
    max_risk = 5000.0,
    max_invalid_fraction = 0.1,
    max_bid_ask_spread = 1.0,
    entry_slippage = 0.05,
    stop_loss_slippage = 0.05,
    max_win_rate = 0.95,
    fees_per_leg = 0.8,
    start_date = date(2025, 1, 1)
)



# result = optimize_iterative_strategy_from_csv(
#     "pf_006",
#     "CB30_high SPS",
#     max_iterations=20,
#     metric=_cuda_metric,
#     optimizer_parameters={
#         "max_conjunctions": 3,
#         "max_population": 2**10,
#         "generations": 20000,
#         "crossover_rate": 1.0,
#         "fine_grained_crossover_probability": 1.0,
#         "survival_rate": 0.5,
#         "boolean_complexity_penalty": 0.05,
#         "continuous_complexity_penalty": 0.1,
#         "complexity_penalty_percentage": 50.0,
#         "mutation_rate": 0.02,
#         "fixed_active_conjunctions": True,
#         "initial_atom_probability": 0.05,
#         "simplify": True,
#         "missing_exit_only_penalty": 1000.0,
#     },
#     start_date=date(2023, 1, 1),
#     # end_date=date(2026, 11, 12),
#     features_file="data/results/portfolios/pf_006/my_features.yaml",
#     # output_csv="optimized.csv",
#     config_file = "data/results/portfolios/pf_006/strike_grid_test.yaml",
#     max_risk = 5000.0,
#     max_invalid_fraction = 0.1,
#     max_bid_ask_spread = 1.0,
#     entry_slippage = 0.05,
#     stop_loss_slippage = 0.05,
#     max_win_rate = 0.95,
#     output_csv = "data/results/portfolios/pf_006/optimized.csv",
#     fees_per_leg = 0.8,
#     preserve_best_filters=True,
#     preserve_history=True
# )

# print("\n".join([f"{c}" for c in result[0].winning_configurations]))
