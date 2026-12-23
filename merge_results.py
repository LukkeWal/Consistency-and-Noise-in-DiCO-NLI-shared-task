"""Merge the results.csv files of parallel cluster jobs into one file with unique IDs.

Usage: python merge_results.py runs/*/results.csv --output results_habrok.csv

Each input file numbers its runs from 1. The merge renumbers `id` and `group_id` so they stay
unique and seeds of one call stay linked, and adds a `source` column with the input folder name.
Saved models keep their original folder name; use `source` plus the old ID to find them.
"""
import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results_habrok.csv"))
    args = parser.parse_args()

    tables, fieldnames = [], []
    for path in sorted(args.inputs):
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            rows = list(reader)
        if rows:
            tables.append((path, rows))
            fieldnames += [name for name in reader.fieldnames if name not in fieldnames]
    if not tables:
        parser.error("No rows found in the input files")

    fieldnames = [name for name in fieldnames if name not in ("id", "group_id")]
    fieldnames = ["id", "group_id", "source", "source_id", *fieldnames]
    if args.output.exists():
        parser.error(f"{args.output} already exists; choose another --output")
    next_id, merged = 1, []
    for path, rows in tables:
        mapping = {}
        for row in rows:
            mapping[row["id"]] = str(next_id)
            next_id += 1
        for row in rows:
            merged.append({**row, "source": path.parent.name, "source_id": row["id"],
                           "id": mapping[row["id"]],
                           "group_id": mapping.get(row.get("group_id") or row["id"], mapping[row["id"]])})
    with args.output.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(merged)
    print(f"Merged {len(merged)} runs from {len(tables)} files into {args.output}")


if __name__ == "__main__":
    main()
