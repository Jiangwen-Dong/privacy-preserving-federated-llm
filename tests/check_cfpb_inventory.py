"""Independently verify a real CFPB inventory with SQLite and export its monthly counts."""

import argparse
import csv
import hashlib
import io
import json
import sqlite3
import zipfile
from collections import Counter
from contextlib import closing
from datetime import timedelta
from pathlib import Path

from fedllm.cfpb import ARCHIVE_SHA256, COMPANIES, PRODUCTS, template_key
from fedllm.cfpb_inventory import ARCHIVES, COHORT_SHA256, START, STOP


def source_rows(path, digest):
    with path.open("rb") as raw:
        if hashlib.file_digest(raw, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected archive bytes for {path.name}")
        raw.seek(0)
        with zipfile.ZipFile(raw) as z:
            member, = [f for f in z.namelist() if f.lower().endswith(".csv")]
            with z.open(member) as stream, io.TextIOWrapper(stream, encoding="utf-8-sig", newline="") as text:
                yield from csv.DictReader(text)


def check(reference, archives, report, monthly_csv):
    daily, source = Counter(), Counter()
    cohort = hashlib.sha256()
    sources = [(reference, ARCHIVE_SHA256)] + [(archives / name, digest) for name, _, digest in ARCHIVES]
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE candidates(d TEXT, i INTEGER, company TEXT, label INTEGER, text TEXT, template TEXT)")
        db.execute("CREATE TABLE kept(i INTEGER PRIMARY KEY, template TEXT UNIQUE)")
        csv.field_size_limit(8 * 1024 * 1024)
        for index, (path, digest) in enumerate(sources):
            history = index == 0
            for row in source_rows(path, digest):
                day = row["Date received"]
                if history and not "2024-04-01" <= day < "2024-07-01":
                    continue
                co, product = row["Company"], row["Product"]
                if product not in PRODUCTS or (co not in COMPANIES and (not history or day >= "2024-06-01")):
                    continue
                content = row["Consumer complaint narrative"].strip()
                if not history:
                    source[day, co, 0] += 1
                    source[day, co, 1] += bool(content)
                if content:
                    db.execute("INSERT INTO candidates VALUES (?,?,?,?,?,?)",
                               (day, int(row["Complaint ID"]), co, PRODUCTS.index(product),
                                content, template_key(content)))
            for day, row_id, co, label, content, key in db.execute(
                    "SELECT * FROM candidates ORDER BY d,i,company,label,text"):
                added = db.execute("INSERT OR IGNORE INTO kept VALUES (?,?)", (row_id, key)).rowcount
                if added and not history:
                    daily[day, co, label] += 1
                    line = json.dumps([day, row_id, co, label, content], ensure_ascii=False) + "\n"
                    cohort.update(line.encode())
            db.execute("DELETE FROM candidates")
    if cohort.hexdigest() != COHORT_SHA256 or report["cohort_sha256"] != COHORT_SHA256:
        raise ValueError("Independent cohort identity mismatch")
    dates = [(START + timedelta(days=i)).isoformat() for i in range((STOP - START).days)]
    if sorted(report["daily_counts"]) != dates or sorted(report["daily_source_counts"]) != dates:
        raise ValueError("Missing or unexpected calendar dates")
    months = sorted({day[:7] for day in dates})
    if sorted(report["monthly_counts"]) != months:
        raise ValueError("Missing or unexpected months")
    monthly, coverage = Counter(), Counter()
    for day in dates:
        for i, co in enumerate(COMPANIES):
            values = [daily[day, co, j] for j in range(len(PRODUCTS))]
            raw = [source[day, co, j] for j in range(2)]
            if values != report["daily_counts"][day][i] or raw != report["daily_source_counts"][day][i]:
                raise ValueError(f"Independent daily counts differ for {co} on {day}")
            for j, n in enumerate(values):
                monthly[day[:7], co, j] += n
            for j, n in enumerate(raw):
                coverage[day[:7], co, j] += n
    export = []
    for month in months:
        for i, co in enumerate(COMPANIES):
            values = [monthly[month, co, j] for j in range(len(PRODUCTS))]
            if values != report["monthly_counts"][month][i]:
                raise ValueError(f"Independent monthly counts differ for {co} in {month}")
            export.append([month, co, *values, coverage[month, co, 0], coverage[month, co, 1]])
    if monthly_csv:
        with monthly_csv.open("x", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(["month", "company", *PRODUCTS, "all_matching_structured", "nonempty_before_dedup"])
            writer.writerows(export)
    print(f"Verified the ordered cohort, {len(dates)} calendar days and {len(export)} monthly company rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference-archive", "archives", "report"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--monthly-csv", type=Path)
    args = parser.parse_args()
    check(args.reference_archive, args.archives, json.loads(args.report.read_text()), args.monthly_csv)
