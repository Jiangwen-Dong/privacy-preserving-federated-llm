"""Count the independent CFPB company cohort using pinned archives and no model predictions."""

import argparse
import csv
import hashlib
import io
import json
import statistics
import zipfile
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

from .cfpb import ARCHIVE_SHA256, COMPANIES, PRODUCTS, eligible_candidates, first_occurrences


START = date(2024, 8, 1)
STOP = date(2026, 8, 1)
DEVELOPMENT_SPLITS_SHA256 = "d2aa9746f3d988f4a09b9422703a4ecc70b5d8774765da36b2a8299508b53d68"
COHORT_SHA256 = "30a50dd46717188243440575d7e9b9d8e06b24c5d54be53d89b1696d69a37386"
# Publisher filename, exclusive end of its receipt-date window, and exact ZIP digest.
ARCHIVES = (
    ("CCDB_Export_7_August_2024_through_October_2024.zip", "2024-11-01", "f053000c342bfd08bc6f8f382290f623e34b166cb56760c0726ed15e296a6d74"),
    ("CCDB_Export_8_November_2024_through_December_2024.zip", "2025-01-01", "24b3326a954c0edeff33318b157d12eef5a59547f6f274f9236f1ceaba988a74"),
    ("CCDB_Export_9_January_2025_through_February_2025.zip", "2025-03-01", "11c18bb0973eed8f5e4f66e2979346af0671a3aefcb5a6b9eec73009d53cff64"),
    ("CCDB_Export_10_March_2025_through_April_2025.zip", "2025-05-01", "356822a5e9f295398f2e75bfff25b4760365845432c31e87e689be2c2c0c88ef"),
    ("CCDB_Export_11_May_2025_through_June_2025.zip", "2025-07-01", "b7c8475a183e5a01f72aec794d6bc9d8a12a98cce272b3b406d9a0b067479adb"),
    ("CCDB_Export_12_July_2025_through_August_2025.zip", "2025-09-01", "dcc75521581b124f13d6d4b62c2947ccd06a017a09b1dfa7ddeb2d73548554fa"),
    ("CCDB_Export_13_September_2025_through_October_2025.zip", "2025-11-01", "4a48c4e32ab78d8b1c3c910c4e14a62cd9fb50355e60708c1f85e5601858bc9f"),
    ("CCDB_Export_14_November_2025_through_December_2025.zip", "2026-01-01", "44fd05c01c9e90ae1abd6e0659898ec7362e7a6a53740e6b18a8d0a0ff3749e7"),
    ("CCDB_Export_15_January_2026_through_February_2026.zip", "2026-03-01", "437eee7adcc3e4342d1eafd8d716c4ef149e29c6a68c5ce3c379d1dc82c14b22"),
    ("CCDB_Export_16_March_2026.zip", "2026-04-01", "0d337dac973d1fdf874c1d9cd5909502bb29a71334543572f0b1aedcd5a58d24"),
    ("CCDB_Export_17_April_2026.zip", "2026-05-01", "6f2ef5624c1bd76abcf2d39f693a0571c91fc8c08edf4dd7338516a3f913b30c"),
    ("CCDB_Export_18_May_2026.zip", "2026-06-01", "311fe537afac63230d52f41529bb91361ce5a9844d7450866538bb0456bceade"),
    ("CCDB_Export_19_June_2026.zip", "2026-07-01", "3021c8af9eeed4971a92f15be21c7ce08cf3c1337151de255e5b12bf782049df"),
    ("CCDB_Export_20_July_2026.zip", "2026-08-01", "aafebbaaf0962c3d29532411ac2133c01bae830b7ea6ed1931a6e42278437d18"),
)


def read_archive(path, digest):
    with path.open("rb") as raw:
        if hashlib.file_digest(raw, "sha256").hexdigest() != digest:
            raise ValueError(f"Archive checksum mismatch for {path.name}")
        raw.seek(0)
        with zipfile.ZipFile(raw) as archive:
            member, = [entry for entry in archive.namelist() if entry.lower().endswith(".csv")]
            with archive.open(member) as source, io.TextIOWrapper(source, encoding="utf-8-sig", newline="") as stream:
                csv.field_size_limit(8 * 1024 * 1024)
                reader = csv.DictReader(stream)
                fields = {"Date received", "Company", "Product", "Consumer complaint narrative", "Complaint ID"}
                if not fields.issubset(reader.fieldnames or []):
                    raise ValueError(f"Incomplete CFPB columns in {path.name}")
                yield from reader


def development_keys(rows):
    seen_ids, seen_templates = set(), set()
    hashes = {split: [hashlib.sha256() for _ in COMPANIES] for split in ("train", "validation")}
    reference = eligible_candidates(rows, date(2024, 4, 1), date(2024, 7, 1), external_before=date(2024, 6, 1))
    for day, _, company, label, content, _ in first_occurrences(reference, seen_ids, seen_templates):
        if company in COMPANIES:
            split = "train" if day.month < 6 else "validation"
            line = json.dumps({"text": content, "label": label}, ensure_ascii=False) + "\n"
            hashes[split][COMPANIES.index(company)].update(line.encode())
    digests = {k: [h.hexdigest() for h in group] for k, group in hashes.items()}
    if hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest() != DEVELOPMENT_SPLITS_SHA256:
        raise ValueError("April–June records differ from the six original development splits")
    return seen_ids, seen_templates


def dated_rows(rows, start, stop, available_days, source_counts):
    for row in rows:
        day = date.fromisoformat(row["Date received"])
        if not start <= day < stop:
            raise ValueError(f"Unexpected receipt date {day} in archive for [{start}, {stop})")
        available_days.add(day)
        company = row["Company"]
        if company in COMPANIES and row["Product"] in PRODUCTS:
            source_counts[day, company, "structured"] += 1
            if row["Consumer complaint narrative"].strip():
                source_counts[day, company, "with_text"] += 1
        yield row


def volume_correlations(days, values):
    strata = defaultdict(list)
    keys = [(day.year, day.month, day.weekday()) for day in days]
    for key, value in zip(keys, values, strict=True):
        strata[key].append(value)
    means = {k: statistics.mean(group) for k, group in strata.items()}
    residual = [v - means[k] for k, v in zip(keys, values, strict=True)]
    result = {}
    for lag in (1, 7):
        left, right = residual[:-lag], residual[lag:]
        result[lag] = (statistics.correlation(left, right) if len(left) >= 2
                       and min(left) < max(left) and min(right) < max(right) else None)
    return result


def aggregate_counts(counts, available_days, start, stop):
    days = [start + timedelta(days=i) for i in range((stop - start).days)]
    months = sorted({day.isoformat()[:7] for day in days})
    monthly = {m: [[0] * len(PRODUCTS) for _ in COMPANIES] for m in months}
    daily = []
    for day in days:
        sites = [[counts[day, company, label] for label in range(len(PRODUCTS))] for company in COMPANIES]
        for site, products in enumerate(sites):
            for label, n in enumerate(products):
                monthly[day.isoformat()[:7]][site][label] += n
        daily.append(sites)
    company_stats = []
    for site in range(len(COMPANIES)):
        volumes = [sum(sites[site]) for sites in daily]
        totals = [sum(monthly[m][site][i] for m in months) for i in range(len(PRODUCTS))]
        company_stats.append({"product_counts": totals, "active_days": sum(v > 0 for v in volumes),
                              "volume_correlations": volume_correlations(days, volumes)})
    return {"start_inclusive": start.isoformat(), "stop_exclusive": stop.isoformat(), "calendar_days": len(days),
            "raw_dates_missing": [d.isoformat() for d in days if d not in available_days],
            "all_companies_active_days": sum(all(sum(row) for row in sites) for sites in daily),
            "companies": COMPANIES, "products": PRODUCTS, "per_company": company_stats,
            "monthly_counts": monthly, "daily_counts": {d.isoformat(): x for d, x in zip(days, daily, strict=True)}}


def inventory(reference_archive, directory):
    seen_ids, seen_templates = development_keys(read_archive(reference_archive, ARCHIVE_SHA256))
    counts, source_counts, available_days, sources = Counter(), Counter(), set(), []
    cohort = hashlib.sha256()
    start = START
    for filename, end, digest in ARCHIVES:
        stop = date.fromisoformat(end)
        rows = dated_rows(read_archive(directory / filename, digest), start, stop, available_days, source_counts)
        candidates = list(eligible_candidates(rows, start, stop))
        kept = 0
        for day, row_id, company, label, content, _ in first_occurrences(candidates, seen_ids, seen_templates):
            counts[day, company, label] += 1
            # A single digest binds the ordered case identities, labels and exact inference inputs.
            packet = json.dumps([day.isoformat(), row_id, company, label, content], ensure_ascii=False) + "\n"
            cohort.update(packet.encode())
            kept += 1
        sources.append({"file": filename, "sha256": digest, "eligible": len(candidates), "retained": kept})
        start = stop
    if start != STOP or sum(counts.values()) != sum(s["retained"] for s in sources):
        raise ValueError("Cohort coverage or totals do not reconcile")
    if cohort.hexdigest() != COHORT_SHA256:
        raise ValueError("Cases, labels or inference inputs differ from the frozen independent cohort")
    report = aggregate_counts(counts, available_days, START, STOP)
    if sum(n for (_, _, field), n in source_counts.items() if field == "with_text") != sum(s["eligible"] for s in sources):
        raise ValueError("Source narrative coverage differs from the pre-deduplication count")
    report["daily_source_columns"] = ["matching_structured", "with_text_before_deduplication"]
    report["daily_source_counts"] = {}
    for iso in report["daily_counts"]:
        day = date.fromisoformat(iso)
        report["daily_source_counts"][iso] = [[source_counts[day, co, "structured"], source_counts[day, co, "with_text"]]
                                              for co in COMPANIES]
    report.update(archives=sources, cohort_sha256=cohort.hexdigest(), development_archive_sha256=ARCHIVE_SHA256)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-archive", required=True, type=Path)
    parser.add_argument("--archives", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new inventory output file")
    result = inventory(args.reference_archive, args.archives)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
        output.write("\n")
