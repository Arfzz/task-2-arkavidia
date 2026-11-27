#!/usr/bin/env python3
"""Strict pre-upload submission gatekeeper for Kaggle Task-2 Datavidia 11.0."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

EXPECTED_ROWS = 3180
VALID_CLASSES = (
    "Earthquake",
    "Explosion",
    "Fire",
    "Hurricane",
    "Tsunami",
    "Volcano",
)
VALID_CLASS_SET = set(VALID_CLASSES)


def read_submission_csv(path: Path) -> tuple[list[str], list[tuple[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError(f"Empty CSV file: {path}")
        rows = [(r[0].strip(), r[1].strip()) if len(r) >= 2 else ("", "") for r in reader]
    return header, rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Task-2 Datavidia 11.0 submission CSV.")
    parser.add_argument("--sub", required=True, type=Path, help="Path to candidate submission CSV.")
    parser.add_argument("--sample", type=Path, default=None, help="Optional path to sample_submission.csv.")
    parser.add_argument("--prev", type=Path, default=None, help="Optional previous best submission CSV for diff.")
    parser.add_argument(
        "--clusters",
        type=Path,
        default=None,
        help="Optional event_clusters CSV/Parquet (requires pandas for Parquet) for purity check.",
    )
    parser.add_argument("--cluster-col", default="leiden_fine", help="Cluster column name in --clusters file.")
    args = parser.parse_args()

    errors: list[str] = []
    warnings: list[str] = []

    if not args.sub.exists():
        print(f"[FAIL] Submission file not found: {args.sub}")
        return 1

    header, rows = read_submission_csv(args.sub)
    if header != ["Id", "Phenomenon"]:
        errors.append(f"Invalid header {header!r}; expected ['Id', 'Phenomenon'].")

    if len(rows) != EXPECTED_ROWS:
        errors.append(f"Row count mismatch: got {len(rows)}, expected {EXPECTED_ROWS}.")

    ids = [r[0] for r in rows]
    labels = [r[1] for r in rows]

    empty_ids = sum(1 for x in ids if not x)
    empty_labels = sum(1 for y in labels if not y)
    if empty_ids:
        errors.append(f"Found {empty_ids} empty Id values.")
    if empty_labels:
        errors.append(f"Found {empty_labels} empty Phenomenon values.")

    id_counts = Counter(ids)
    dups = [k for k, v in id_counts.items() if v > 1]
    if dups:
        errors.append(f"Found {len(dups)} duplicate Id values (examples: {dups[:5]}).")

    invalid_labels = sorted({y for y in labels if y and y not in VALID_CLASS_SET})
    if invalid_labels:
        errors.append(f"Invalid Phenomenon labels (must be exact case): {invalid_labels}.")

    if args.sample is not None:
        if not args.sample.exists():
            errors.append(f"Sample submission file not found: {args.sample}")
        else:
            _, sample_rows = read_submission_csv(args.sample)
            sample_ids = [r[0] for r in sample_rows]
            sub_id_set = set(ids)
            sample_id_set = set(sample_ids)
            missing = sorted(sample_id_set - sub_id_set)
            extra = sorted(sub_id_set - sample_id_set)
            if missing:
                errors.append(f"Missing {len(missing)} sample IDs (examples: {missing[:5]}).")
            if extra:
                errors.append(f"Found {len(extra)} unknown extra IDs (examples: {extra[:5]}).")
            if not missing and not extra and ids != sample_ids:
                warnings.append("Row order differs from sample_submission.csv (allowed, but exact order preferred).")

    counts = Counter(labels)
    total = max(len(rows), 1)
    print("\n=== Task-2 Datavidia 11.0 Submission Verification ===")
    print(f"File: {args.sub} ({len(rows)} rows)")
    print("\nClass Distribution:")
    for cls in VALID_CLASSES:
        c = counts.get(cls, 0)
        pct = 100.0 * c / total
        bar = "#" * int(round(pct / 2))
        print(f"  {cls:<12s}: {c:4d} ({pct:5.2f}%) {bar}")
        if c == 0:
            warnings.append(f"Class '{cls}' has 0 predictions (guarantees -0.1667 Macro F1 ceiling penalty!).")
        elif c < 15:
            warnings.append(f"Class '{cls}' has only {c} predictions (<0.5%): inspect for rare-class collapse.")

    eq_pct = 100.0 * counts.get("Earthquake", 0) / total
    if eq_pct < 14.0 or eq_pct > 32.0:
        warnings.append(
            f"Earthquake share is {eq_pct:.2f}% (official 0.06 all-Earthquake baseline implies ~22% prior)."
        )

    if args.prev is not None and args.prev.exists():
        _, prev_rows = read_submission_csv(args.prev)
        prev_map = dict(prev_rows)
        sub_map = dict(rows)
        common_ids = sorted(set(prev_map) & set(sub_map))
        flips = Counter()
        changed = 0
        for cid in common_ids:
            if prev_map[cid] != sub_map[cid]:
                changed += 1
                flips[(prev_map[cid], sub_map[cid])] += 1
        print(f"\nDiff vs Previous ({args.prev.name}): {changed} / {len(common_ids)} changed ({100.0 * changed / max(len(common_ids), 1):.2f}%)")
        if flips:
            print("  Top Transitions (prev -> new):")
            for (old_c, new_c), n in flips.most_common(10):
                print(f"    {old_c:<12s} -> {new_c:<12s}: {n:4d}")

    if args.clusters is not None and args.clusters.exists():
        cluster_map: dict[str, str] = {}
        if args.clusters.suffix.lower() == ".csv":
            with args.clusters.open("r", encoding="utf-8-sig", newline="") as f:
                for rec in csv.DictReader(f):
                    if "Id" in rec and args.cluster_col in rec:
                        cluster_map[rec["Id"].strip()] = str(rec[args.cluster_col]).strip()
        else:
            try:
                import pandas as pd  # type: ignore

                df_c = pd.read_parquet(args.clusters)
                if "Id" in df_c.columns and args.cluster_col in df_c.columns:
                    cluster_map = dict(zip(df_c["Id"].astype(str), df_c[args.cluster_col].astype(str)))
            except Exception as exc:
                warnings.append(f"Could not read cluster file {args.clusters}: {exc}")

        if cluster_map:
            grouped: dict[str, Counter[str]] = defaultdict(Counter)
            for rid, lbl in rows:
                if rid in cluster_map:
                    grouped[cluster_map[rid]][lbl] += 1
            non_trivial = [(cid, cnt) for cid, cnt in grouped.items() if sum(cnt.values()) >= 5 and cid != "-1"]
            if non_trivial:
                weighted_num = sum(cnt.most_common(1)[0][1] for _, cnt in non_trivial)
                weighted_den = sum(sum(cnt.values()) for _, cnt in non_trivial)
                purity = weighted_num / max(weighted_den, 1)
                print(f"\nCluster Purity ({args.cluster_col}, {len(non_trivial)} clusters with n>=5): {purity:.4f}")
                ranked_mixed = sorted(
                    non_trivial,
                    key=lambda item: item[1].most_common(1)[0][1] / sum(item[1].values()),
                )[:5]
                print("  Lowest-Purity Clusters (spot-check for compound disasters or errors):")
                for cid, cnt in ranked_mixed:
                    sz = sum(cnt.values())
                    top2 = ", ".join(f"{k}:{v}" for k, v in cnt.most_common(3))
                    print(f"    cluster={cid:<6s} n={sz:4d} purity={cnt.most_common(1)[0][1]/sz:.2f} [{top2}]")

    if warnings:
        print("\n[WARNINGS]")
        for w in warnings:
            print(f"  - {w}")

    if errors:
        print("\n[FAIL] Blocking errors detected:")
        for e in errors:
            print(f"  - {e}")
        return 1

    print("\n[PASS] Submission passed all hard integrity checks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
