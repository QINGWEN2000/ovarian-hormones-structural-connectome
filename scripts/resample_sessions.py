"""Refit four random-intercept models to participant resamples of the Sessions worksheet."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.optimize import minimize_scalar

if __package__:
    from .resampling_summary import bh_adjust, permutation_p
else:
    from resampling_summary import bh_adjust, permutation_p


def read_sessions(path):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = iter(book['Sessions'].values)
        header = next(rows)
        fields = ['E2_within_z', 'E2_between_z', 'P4_within_z', 'P4_between_z',
                  'visit_order_centered', 'relative_motion_z',
                  'weighted_global_efficiency_z', 'weighted_modularity_q_z']
        cols = [header.index(f) for f in fields]
        person, visit = header.index('participant'), header.index('visit_order')
        visits = defaultdict(dict)
        for row in rows:
            subject, order = row[person], row[visit]
            if order in visits[subject]:
                raise ValueError('Duplicate visit order for a participant')
            visits[subject][order] = [row[k] for k in cols]
        if not visits or any(set(v) != {1, 2, 3} for v in visits.values()):
            raise ValueError('Every participant must have visits 1, 2 and 3')
        data = np.array([[visits[s][v] for v in (1, 2, 3)] for s in sorted(visits)], dtype=float)
        if not np.isfinite(data).all():
            raise ValueError('The design contains missing or non-finite values')
        return data
    finally:
        book.close()


def slope(panel):
    groups, visits, cols = panel.shape
    p = cols - 1
    means = panel.mean(axis=1)
    deviations = (panel - means[:, None, :]).reshape(-1, cols)
    within = deviations.T @ deviations
    between = visits * (means.T @ means)

    # Relative precision of the group means is 1 / (1 + visits * variance_ratio).
    def fit(log_precision, coefficient=False):
        gram = within + np.exp(log_precision) * between
        xx, xy = gram[:p, :p], gram[:p, p]
        beta = np.linalg.solve(xx, xy)
        if coefficient:
            return beta[1]
        residual_ss = gram[p, p] - xy @ beta
        if residual_ss <= 0:
            raise ValueError('The design has no positive residual variance')
        return (groups * visits - p) * np.log(residual_ss) + np.linalg.slogdet(xx)[1] - groups * log_precision

    optimum = minimize_scalar(fit, bounds=(-24, 0), method='bounded', options={'xatol': 1e-9})
    if not optimum.success:
        raise RuntimeError('REML profiling failed')
    point = 0.0 if fit(0.0) <= optimum.fun else optimum.x
    return fit(point, coefficient=True)


def design_panels(data):
    panels = {}
    for ycol, outcome in ((6, 'efficiency'), (7, 'modularity')):
        for xcol, hormone in ((0, 'E2'), (2, 'P4')):
            panels[f'{hormone}_{outcome}'] = np.stack(
                [np.ones(data.shape[:2]), data[:, :, xcol], data[:, :, xcol + 1],
                 data[:, :, 4], data[:, :, 5], data[:, :, ycol]], axis=-1)
    return panels


def generate(models, draws, seed, permute):
    groups, visits = next(iter(models.values())).shape[:2]
    stream = 29 if permute else 11
    for rep in range(draws):
        rng = np.random.default_rng(np.random.SeedSequence([seed, stream, rep]))
        if permute:
            order = np.stack([rng.permutation(visits) for _ in range(groups)])
        else:
            ids = rng.integers(groups, size=groups)
        for name, x in models.items():
            if permute:
                panel = x.copy()
                panel[:, :, 1] = np.take_along_axis(x[:, :, 1], order, axis=1)
            else:
                panel = x[ids]
            yield name, rep, slope(panel)


def save_draws(path, generator):
    betas = defaultdict(list)
    with path.open('w', encoding='utf-8', newline='') as output:
        writer = csv.writer(output, delimiter='\t', lineterminator='\n')
        writer.writerow(['model_id', 'replicate', 'beta_within'])
        for model, rep, estimate in generator:
            writer.writerow([model, rep, estimate])
            betas[model].append(estimate)
    return betas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workbook', type=Path)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--permutations', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=20260817)
    args = parser.parse_args()
    if min(args.bootstrap, args.permutations) < 1 or args.seed < 0:
        parser.error('Use positive draw counts and a non-negative seed')
    models = design_panels(read_sessions(args.workbook))
    observed = {key: slope(panel) for key, panel in models.items()}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bootstrap = save_draws(args.output_dir / 'session_bootstrap_draws.tsv',
                           generate(models, args.bootstrap, args.seed, False))
    null = save_draws(args.output_dir / 'session_permutation_draws.tsv',
                      generate(models, args.permutations, args.seed, True))
    p_values = [permutation_p(observed[n], null[n]) for n in models]
    with (args.output_dir / 'session_resampling_summary.tsv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, delimiter='\t', lineterminator='\n')
        writer.writerow(['model_id', 'estimate', 'percentile_lower', 'percentile_upper', 'permutation_p', 'permutation_bh_q'])
        for name, p, q in zip(models, p_values, bh_adjust(p_values)):
            limits = np.quantile(bootstrap[name], [.025, .975])
            writer.writerow([name, observed[name], *limits, p, q])


if __name__ == '__main__':
    main()
