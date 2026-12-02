"""Prepare company-local temporal splits from the pinned CFPB public narrative archive."""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import tempfile
import zipfile
from collections import Counter
from datetime import date
from pathlib import Path
from unicodedata import normalize

ARCHIVE_URL = "https://files.consumerfinance.gov/f/documents/CCDB_Export_6_April_2024_through_July_2024.zip"
ARCHIVE_SHA256 = "c8a6fb0d98287958e2c19b47e1a4211c4e43225d27123a3ca08d730a2b4ae0a5"
COMPANIES = ("BANK OF AMERICA, NATIONAL ASSOCIATION", "JPMORGAN CHASE & CO.", "WELLS FARGO & COMPANY")
PRODUCTS = ("Checking or savings account", "Credit card", "Mortgage")


def template_key(content):
    normalized = normalize("NFKC", content).casefold()
    masked = re.sub(r"\b(?:x{2,}|\d+)\b", " mask ", normalized)
    return hashlib.sha256(" ".join(re.findall(r"\w+", masked)).encode()).digest()


def eligible_candidates(rows, start, stop, *, external_before=None):
    for row in rows:
        day = date.fromisoformat(row["Date received"])
        if not start <= day < stop:
            continue
        company = row["Company"]
        if company not in COMPANIES and (external_before is None or day >= external_before):
            continue
        product, text = row["Product"], row["Consumer complaint narrative"].strip()
        if product not in PRODUCTS or not text:
            continue
        yield day, int(row["Complaint ID"]), company, PRODUCTS.index(product), text


def first_occurrences(candidates, seen_ids, seen_templates):
    for day, row_id, company, label, content in sorted(candidates):
        template = template_key(content)
        if template in seen_templates or row_id in seen_ids:
            continue
        seen_ids.add(row_id)
        seen_templates.add(template)
        yield day, row_id, company, label, content, template


def prepare_rows(rows, root, *, public_per_label=50, monitor_per_label=10):
    candidates = list(eligible_candidates(rows, date(2024, 4, 1), date(2024, 8, 1), external_before=date(2024, 6, 1)))
    groups = {site: {split: [] for split in ("train", "validation", "test")} for site in range(len(COMPANIES))}
    validation_days = [[] for _ in COMPANIES]
    external = [[] for _ in PRODUCTS]
    seen_ids = set()
    for day, _, company, label, content, template in first_occurrences(candidates, seen_ids, set()):
        item = {"text": content, "label": label}
        if company in COMPANIES:
            split = "train" if day.month < 6 else "validation" if day.month == 6 else "test"
            site = COMPANIES.index(company)
            groups[site][split].append(item)
            if split == "validation":
                validation_days[site].append(day.isoformat())
        else:
            external[label].append((template, item))

    root.mkdir(parents=True, exist_ok=True)
    def save(path, records):
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records).encode()
        path.write_bytes(payload)
        return hashlib.sha256(payload).hexdigest()

    calibration, monitor = [], []
    for group in external:
        if len(group) < public_per_label + monitor_per_label:
            raise ValueError("Too few external-company training-period public examples")
        ordered = [item for _, item in sorted(group, key=lambda pair: pair[0])]
        calibration.extend(ordered[:public_per_label])
        monitor.extend(ordered[public_per_label:public_per_label + monitor_per_label])
    calibration_hash = save(root / "public/calibration.jsonl", calibration)
    monitor_hash = save(root / "public/validation.jsonl", monitor)
    counts, hashes = {}, {}
    for split in ("train", "validation", "test"):
        counts[split], hashes[split] = [], []
        for site, files in groups.items():
            records = files[split]
            if not records:
                raise ValueError(f"Empty prespecified {split} at site {site}")
            histogram = Counter(record["label"] for record in records)
            counts[split].append([histogram[i] for i in range(len(PRODUCTS))])
            hashes[split].append(save(root / f"node-{site}/{split}.jsonl", records))
    sizes = [sum(count) for count in counts["train"]]
    audit = {"partition_seed": 0, "shard_sizes": sizes, "shard_sha256": hashes["train"],
             "label_counts": counts["train"], "site_split_sha256": hashes, "site_split_label_counts": counts,
             "public_sha256": {"calibration": calibration_hash, "validation": monitor_hash}}
    benchmark = {"dataset": "CFPB/CCDB-2024-Apr-Jul", "dataset_revision": ARCHIVE_SHA256, "nodes": len(COMPANIES),
                 "source_url": ARCHIVE_URL, "companies": COMPANIES, "label_names": PRODUCTS, "seed": 0,
                 "partition_seed": 0, "partition_kind": "company_time", "shard_sizes": sizes,
                 "calibration_sha256": calibration_hash, "calibration_records": len(calibration),
                 "validation_sha256": monitor_hash, "public_monitor_records": len(monitor),
                 "eligible_duplicates_dropped": len(candidates) - len(seen_ids), "audit_sha256": hashlib.sha256(
                     json.dumps(audit, sort_keys=True).encode()).hexdigest()}
    (root / "public/benchmark.json").write_text(json.dumps(benchmark, indent=2))
    (root / "audit.json").write_text(json.dumps(audit, indent=2))
    for site, days in enumerate(validation_days):
        (root / f"node-{site}/validation-days.json").write_text(json.dumps(
            {"validation_sha256": hashes["validation"][site], "days": days}))
    return audit


def prepare(archive, output):
    with archive.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("CFPB archive differs from the pinned publisher download")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        staging = Path(scratch) / "prepared"
        with zipfile.ZipFile(archive) as contents:
            name, = [name for name in contents.namelist() if name.lower().endswith(".csv")]
            with contents.open(name) as binary, io.TextIOWrapper(binary, encoding="utf-8-sig", newline="") as csvfile:
                csv.field_size_limit(8 * 1024 * 1024)
                audit = prepare_rows(csv.DictReader(csvfile), staging)
        os.rename(staging, output)
    print(json.dumps({"companies": COMPANIES, "products": PRODUCTS, "counts": audit["site_split_label_counts"]}))


def audit_company_files(root):
    """Offline audit of the public company benchmark, including duplicate templates."""
    benchmark = json.loads((root / "public/benchmark.json").read_text())
    audit = json.loads((root / "audit.json").read_text())
    if (benchmark["dataset_revision"] != ARCHIVE_SHA256 or benchmark["companies"] != list(COMPANIES)
            or benchmark["label_names"] != list(PRODUCTS) or audit["shard_sha256"] != audit["site_split_sha256"]["train"]
            or audit["label_counts"] != audit["site_split_label_counts"]["train"]
            or audit["shard_sizes"] != [sum(row) for row in audit["label_counts"]]
            or benchmark["shard_sizes"] != audit["shard_sizes"]
            or hashlib.sha256(json.dumps(audit, sort_keys=True).encode()).hexdigest() != benchmark["audit_sha256"]):
        raise ValueError("Company benchmark and audit differ")
    seen = set()
    def check(path, digest):
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError(f"Unexpected checksum in {path}")
        counts = [0] * len(PRODUCTS)
        for line in payload.splitlines():
            row = json.loads(line)
            if set(row) != {"text", "label"} or row["label"] not in range(len(PRODUCTS)):
                raise ValueError(f"Unexpected model fields in {path}")
            key = template_key(row["text"])
            if key in seen:
                raise ValueError(f"Duplicate template in {path}")
            seen.add(key)
            counts[row["label"]] += 1
        return counts

    for split, digest in audit["public_sha256"].items():
        check(root / f"public/{split}.jsonl", digest)
    for split in ("train", "validation", "test"):
        for rank in range(len(COMPANIES)):
            counts = check(root / f"node-{rank}/{split}.jsonl", audit["site_split_sha256"][split][rank])
            if counts != audit["site_split_label_counts"][split][rank]:
                raise ValueError("Company label counts differ from the prepared audit")
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.archive, args.output)
