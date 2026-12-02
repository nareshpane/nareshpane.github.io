"""Entropy reconstruction on the feasible maximum-throughput transport face."""

import numpy as np
from scipy.optimize import linprog


def reconstruct(case, optimum, decay_km):
    """Balance a positive gravity prior over real arcs and two unmatched margins."""
    n_source, n_dest = len(case.source), len(case.demand)
    # One residual-supply column and one unsatisfied-demand row. No dummy-to-dummy edge.
    rows = np.r_[case.source_index, np.arange(n_source), np.full(n_dest, n_source)]
    cols = np.r_[case.demand_index, np.full(n_source, n_dest), np.arange(n_dest)]
    supply = np.r_[case.source, max(0, case.demand.sum() - optimum.throughput)]
    demand = np.r_[case.demand, max(0, case.source.sum() - optimum.throughput)]
    pseudo_solution = np.r_[optimum.flows, case.source - optimum.supply_used,
                            case.demand - optimum.demand_served]
    support = pseudo_solution > 1e-6
    matrix = np.vstack((np.arange(len(supply))[:, None] == rows, np.arange(len(demand))[:, None] == cols))
    targets = np.r_[supply, demand]
    # At maximum throughput some structurally allowed cells are forced to zero.
    # Each support LP exposes remaining positive cells without mistaking one optimal LP basis for the whole face.
    iterations = 0
    support_bias = 0.02
    while not support.all():
        witness = linprog(-(~support).astype(float), A_eq=matrix, b_eq=targets, method="highs")
        if not witness.success:
            raise ValueError(witness.message)
        revealed = (witness.x > 1e-6) & ~support
        if not revealed.any():
            break
        support |= revealed
        iterations += 1
    weights = supply[rows] * demand[cols]
    weights[:len(case.arcs)] *= np.exp(-case.arcs.loaded_km.to_numpy() / decay_km)
    weights[len(case.arcs):] *= support_bias
    weights[~support] = 0
    if weights.sum() == 0:
        return weights[:len(case.arcs)], 0, 0.0, iterations
    weights *= supply.sum() / weights.sum()
    for step in range(1, 30001):
        row_sum = np.bincount(rows, weights=weights, minlength=len(supply))
        weights *= np.divide(supply, row_sum, out=np.ones_like(supply), where=row_sum > 0)[rows]
        col_sum = np.bincount(cols, weights=weights, minlength=len(demand))
        weights *= np.divide(demand, col_sum, out=np.ones_like(demand), where=col_sum > 0)[cols]
        error = np.max(np.abs(np.bincount(rows, weights=weights, minlength=len(supply)) - supply))
        if error < 2e-8:
            break
    else:
        raise ValueError(f"Entropy balancing failed: residual {error:.6g} ODMT")
    return weights[:len(case.arcs)], step, float(error), iterations
