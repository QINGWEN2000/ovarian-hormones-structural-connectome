"""Recalculate inference from saved coefficients, not images or fresh model fits."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np
from openpyxl import load_workbook


def records(book, sheet, fields):
    rows = iter(book[sheet].values)
    header = next(rows)
    indexes = [header.index(name) for name in fields]
    for row in rows:
        if any(item is not None for item in row):
            yield tuple(row[i] for i in indexes)


def grouped(book, sheet, fields, fitted=False):
    columns = ['model_id', *fields]
    if fitted:
        columns.append('converged')
    groups = defaultdict(dict)
    for row in records(book, sheet, columns):
        model, key = row[:2]
        if key is None or key in groups[model]:
            raise ValueError(f'{sheet}: missing or repeated draw/omission key for {model}')
        if fitted and row[-1] is not True:
            raise ValueError(f'{sheet}: unconverged fit for {model}')
        values = row[2:-1] if fitted else row[2:]
        if not np.isfinite(values).all():
            raise ValueError(f'{sheet}: non-finite measurement for {model}')
        groups[model][key] = values
    return groups


def bca_interval(estimate, draws, omissions):
    draws, omissions = np.asarray(draws), np.asarray(omissions)
    normal = NormalDist()
    proportion = np.mean(draws < estimate)
    residual = omissions.mean() - omissions
    squared = np.sum(residual ** 2)
    if not 0 < proportion < 1 or squared == 0:
        raise ValueError('BCa undefined for degenerate draws or jackknife estimates')
    bias = normal.inv_cdf(proportion)
    acceleration = np.sum(residual ** 3) / (6 * squared ** 1.5)
    probabilities = []
    for tail in (0.025, 0.975):
        z = bias + normal.inv_cdf(tail)
        denom = 1 - acceleration * z
        if denom <= 0:
            raise ValueError('BCa adjustment outside the supported quantile range')
        probabilities.append(normal.cdf(bias + z / denom))
    return np.quantile(draws, probabilities)


def bh_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    scaled = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.empty_like(scaled)
    q[order] = np.minimum(1, np.minimum.accumulate(scaled[::-1])[::-1])
    return q


def permutation_p(observed, null):
    null = np.asarray(null)
    return (1 + np.count_nonzero(np.abs(null) >= abs(observed))) / (len(null) + 1)


def summarize(book):
    primary_rows = list(records(book, 'Primary models',
        ['model_id', 'standardized_beta_within', 'n_participants',
         'bootstrap_valid_replicates', 'permutation_valid_replicates']))
    primary = {m: (estimate, n, b, p) for m, estimate, n, b, p in primary_rows}
    if len(primary) != 4 or len(primary_rows) != 4:
        raise ValueError('Expected one row for each of the four primary coefficients')

    # Studentization uses the full-sample reference fit from the same solver.
    ref_rows = list(records(book, 'Bootstrap intervals', ['model_id', 'estimate', 'model_based_se']))
    reference = {m: (beta, se) for m, beta, se in ref_rows}
    boot = grouped(book, 'Bootstrap draws', ['replicate', 'beta_within'], True)
    perm = grouped(book, 'Permutation draws', ['replicate', 'beta_within'], True)
    jack = grouped(book, 'Primary omissions', ['excluded_participant', 'beta_within'], True)
    student = grouped(book, 'Studentized draws', ['replicate', 'estimate', 'model_based_se'])
    if len(ref_rows) != len(reference) or any(g.keys() != primary.keys() for g in
                                               (reference, boot, perm, jack, student)):
        raise ValueError('Model labels differ across input worksheets')

    first = next(iter(primary))
    paired_ids = sorted(student[first])
    rows, t_draws = [], []
    for model, (estimate, n, n_boot, n_perm) in primary.items():
        if (len(boot[model]) != n_boot or len(perm[model]) != n_perm or len(jack[model]) != n
                or sorted(student[model]) != paired_ids or student[model].keys() != boot[model].keys()
                or jack[model].keys() != jack[first].keys()):
            raise ValueError(f'Incomplete draw or omission series for {model}')
        samples = np.array([item[0] for item in boot[model].values()])
        null = np.array([item[0] for item in perm[model].values()])
        deletes = np.array([item[0] for item in jack[model].values()])
        ref_beta, ref_se = reference[model]
        refits = np.array([student[model][i] for i in paired_ids])
        if not np.isfinite([estimate, ref_beta, ref_se]).all() or ref_se <= 0 or (refits[:, 1] <= 0).any():
            raise ValueError(f'Invalid estimate or standard error for {model}')
        t = (refits[:, 0] - ref_beta) / refits[:, 1]
        t_draws.append(t)
        pl, pu = np.quantile(samples, [0.025, 0.975])
        bl, bu = bca_interval(estimate, samples, deletes)
        tl, tu = ref_beta - ref_se * np.quantile(t, [0.975, 0.025])
        rows.append(dict(model_id=model, estimate=estimate,
                         percentile_lower=pl, percentile_upper=pu, bca_lower=bl, bca_upper=bu,
                         bootstrap_t_lower=tl, bootstrap_t_upper=tu,
                         permutation_p=permutation_p(estimate, null)))

    # One maximum per shared participant resample, across all four slopes.
    critical = np.quantile(np.abs(t_draws).max(axis=0), 0.95)
    for row, q in zip(rows, bh_adjust([row['permutation_p'] for row in rows])):
        beta, se = reference[row['model_id']]
        row.update(permutation_bh_q=q, max_t_critical=critical,
                   simultaneous_lower=beta - critical * se, simultaneous_upper=beta + critical * se)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workbook', type=Path)
    parser.add_argument('output_dir', type=Path)
    args = parser.parse_args()
    book = load_workbook(args.workbook, read_only=True, data_only=True)
    try:
        rows = summarize(book)
    finally:
        book.close()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / 'resampling_summary.tsv').open('w', encoding='utf-8', newline='') as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0], delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
