"""Tabulate the recorded review decisions and overlapping reasons by phase."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook


PHASES = ("M", "O", "L")
DECISIONS = ("PASS", "PASS WITH CAUTION")


def count_sessions(records, flags):
    counts = {k: Counter() for k in ("All sessions", *DECISIONS, *flags)}
    seen = set()
    for row in records:
        key = (row["participant"], row["session"])
        phase, decision = row["est_cycle_phase"], row["graph_final_decision"]
        if key in seen or phase not in PHASES or decision not in DECISIONS:
            raise ValueError("Duplicate visit or unrecognised phase/decision")
        seen.add(key)
        counts["All sessions"][phase] += 1
        counts[decision][phase] += 1
        for flag in flags:
            if row[flag] not in (0, 1):
                raise ValueError(f"Nonbinary flag: {flag}")
            counts[flag][phase] += row[flag]
    return [(k, *(v[p] for p in PHASES), sum(v.values())) for k, v in counts.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    wb = load_workbook(args.workbook, read_only=True, data_only=True)
    try:
        rows = iter(wb["QC by session"].values)
        fields = next(rows)
        flags = fields[fields.index("reasons") + 1:]
        summary = count_sessions((dict(zip(fields, row)) for row in rows), flags)
    finally:
        wb.close()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "qc_by_phase.tsv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(("category", *PHASES, "total"))
        writer.writerows(summary)


if __name__ == "__main__":
    main()
