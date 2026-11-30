"""Summarise undirected, non-negative streamline-weight matrices."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path

import networkx as nx
import numpy as np


def read_weights(path, nodes):
    delimiter = "," if path.suffix.lower() == ".csv" else "\t"
    w = np.loadtxt(path, delimiter=delimiter, ndmin=2)
    if w.shape != (nodes, nodes):
        raise ValueError(f"{path.name}: expected {nodes} by {nodes}, got {w.shape}")
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError(f"{path.name}: non-finite or negative weight")
    if not np.allclose(w, w.T, rtol=1e-10, atol=1e-8):
        raise ValueError(f"{path.name}: expected a symmetric matrix")
    if np.max(np.abs(w.diagonal())) > 1e-8:
        raise ValueError(f"{path.name}: expected a zero diagonal")
    upper = np.triu(w, 1)
    if not np.isfinite(upper.sum()) or upper.sum() <= 0:
        raise ValueError(f"{path.name}: unusable total weight")
    return upper + upper.T


def threshold(w, proportion):
    i, j = np.triu_indices(len(w), k=1)
    edges = w[i, j]
    keep = round(len(edges) * proportion)
    if not 1 <= keep <= np.count_nonzero(edges):
        raise ValueError(f"Cannot retain {keep} positive edges at density {proportion}")
    # Stable ranking leaves tied edges in node-pair order.
    best = np.argsort(-edges, kind="stable")[:keep]
    a, b = i[best], j[best]
    out = np.zeros_like(w)
    out[a, b] = out[b, a] = w[a, b]
    return out


def efficiency(w):
    n = len(w)
    cost = np.full(w.shape, np.inf)
    np.divide(1.0, w, out=cost, where=w > 0)
    np.fill_diagonal(cost, 0)
    for k in range(n):
        cost = np.minimum(cost, cost[:, k, None] + cost[None, k, :])
    inverse = np.zeros_like(cost)
    np.divide(1.0, cost, out=inverse, where=cost > 0)
    return inverse.sum() / (n * (n - 1))


def compare_starts(pair_membership, best):
    same = np.asarray(pair_membership, dtype=float)
    pairs = same.shape[1]
    agreement = np.mean(same == same[best], axis=1)
    shared = same @ same.T
    sizes = same.sum(axis=1)
    expected = np.outer(sizes, sizes) / pairs
    scale = (sizes[:, None] + sizes) / 2 - expected
    a, b = np.triu_indices(len(same), k=1)
    adjusted = np.ones(len(a))
    np.divide((shared - expected)[a, b], scale[a, b], out=adjusted, where=scale[a, b] != 0)
    return float(agreement.mean()), float(adjusted.mean()), float(adjusted.min())


def measure(raw, name, seed, starts, primary):
    mass = np.triu(raw, 1).sum()
    w = raw / mass
    g = nx.from_numpy_array(w)
    components = nx.number_connected_components(g)
    if primary and components != 1:
        raise ValueError(f"{name}: disconnected unthresholded graph")
    n = len(w)
    i, j = np.triu_indices(n, 1)
    q, membership, counts = [], [], []
    for offset in range(starts):
        groups = nx.community.louvain_communities(g, seed=seed + offset, resolution=1)
        q.append(nx.community.modularity(g, groups, resolution=1))
        counts.append(len(groups))
        labels = np.empty(n, dtype=int)
        for index, group in enumerate(groups):
            labels[list(group)] = index
        membership.append(labels[i] == labels[j])
    best = int(np.argmax(q))
    best_agreement, mean_ari, min_ari = compare_starts(membership, best)
    return dict(
        edges=g.number_of_edges(), density=nx.density(g), components=components,
        isolated_nodes=nx.number_of_isolates(g), total_weight=mass,
        efficiency=efficiency(w), modularity_q=q[best], best_seed=seed + best,
        communities=counts[best], n_starts=starts, q_sd=np.std(q, ddof=1),
        q_range=max(q) - min(q), mean_agreement_to_best=best_agreement,
        mean_pairwise_ari=mean_ari, min_pairwise_ari=min_ari,
    )


def analyse(task):
    path, label, nodes, seed, primary_starts, fixed_starts, with_fixed = task
    raw = read_weights(path, nodes)
    rows = [dict(matrix=label, graph="primary", **measure(raw, label, seed, primary_starts, True))]
    if with_fixed:
        for pct in (10, 15, 20, 25):
            out = measure(threshold(raw, pct / 100), label, seed, fixed_starts, False)
            rows.append(dict(matrix=label, graph=f"density_{pct}", **out))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Headerless square TSV/CSV, or a directory of matrices.")
    parser.add_argument("--pattern", default="**/*.tsv", help="File glob relative to the input directory.")
    parser.add_argument("--output", required=True, type=Path, help="Destination TSV.")
    parser.add_argument("--nodes", type=int, default=84)
    parser.add_argument("--seed", type=int, default=1234, help="First Louvain seed.")
    parser.add_argument("--starts", type=int, default=100, help="Starts for each primary graph.")
    parser.add_argument("--fixed-density", action="store_true", help="Also evaluate 10, 15, 20 and 25%% density.")
    parser.add_argument("--fixed-starts", type=int, default=25)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    root = args.input
    if args.nodes < 2 or min(args.starts, args.fixed_starts) < 2 or args.jobs < 1:
        parser.error("Use at least two nodes and starts, and one or more jobs.")
    if args.seed < 0:
        parser.error("The first seed must be non-negative.")
    if not root.exists():
        parser.error("Input not found.")
    if root.resolve() == args.output.resolve():
        parser.error("The output cannot replace the input.")
    if args.output.is_file():
        with args.output.open("rb") as previous:
            if not previous.readline(128).startswith(b"matrix\tgraph\t"):
                parser.error("Refusing to overwrite a file that is not a graph report.")
    if root.is_dir():
        if Path(args.pattern).is_absolute():
            parser.error("Provide a pattern relative to the input directory.")
        paths = sorted(p for p in root.glob(args.pattern) if p.is_file() and p.resolve() != args.output.resolve())
        names = [p.relative_to(root).as_posix() for p in paths]
    else:
        paths, names = [root], [root.name]
    if not paths:
        parser.error("No input matrices matched the pattern.")
    tasks = [(p, n, args.nodes, args.seed, args.starts, args.fixed_starts, args.fixed_density)
             for p, n in zip(paths, names)]
    try:
        if args.jobs == 1:
            rows = list(chain.from_iterable(map(analyse, tasks)))
        else:
            with ProcessPoolExecutor(args.jobs) as pool:
                rows = list(chain.from_iterable(pool.map(analyse, tasks)))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    except (ValueError, OSError, nx.NetworkXException) as err:
        parser.exit(1, f"{parser.prog}: {err}\n")


if __name__ == "__main__":
    main()
