import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

from fedllm.cfpb import COMPANIES, PRODUCTS, audit_company_files, prepare_rows
from fedllm.data import read_client_records
from fedllm.cfpb_uncertainty import paired_intervals


class CompanySplitTests(unittest.TestCase):
    def test_day_bootstrap_keeps_identical_predictions_paired(self):
        counts = np.random.default_rng(42).integers(1, 12, size=(30, 3, 3, 3))
        intervals = paired_intervals(np.stack((counts, counts)), draws=100)
        for row in intervals.values():
            self.assertEqual(row, {"difference_points": 0., "ci95_points": [0., 0.]})

    def test_dates_companies_duplicates_and_inputs(self):
        rows = []
        for site, company in enumerate((*COMPANIES, "Public source")):
            for month in (4, 5, 6, 7):
                for label, product in enumerate(PRODUCTS):
                    rows.append({"Date received": f"2024-{month:02d}-01", "Complaint ID": str(len(rows)),
                                 "Product": product, "Company": company,
                                 "Consumer complaint narrative": f"sample {chr(65+site)} {chr(65+month)} {chr(65+label)} 123"})
        rows.append({**rows[0], "Date received": "2024-07-02", "Complaint ID": "999",
                     "Consumer complaint narrative": rows[0]["Consumer complaint narrative"].replace("123", "555")})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            audit = prepare_rows(reversed(rows), root, public_per_label=1, monitor_per_label=1)
            manifest = json.loads((root / "public/benchmark.json").read_text())
            self.assertEqual(manifest["eligible_duplicates_dropped"], 1)
            self.assertEqual(audit["shard_sizes"], [6, 6, 6])
            self.assertEqual(audit["site_split_label_counts"]["test"], [[1, 1, 1]] * 3)
            self.assertEqual(audit_company_files(root), audit)
            days = json.loads((root / "node-2/validation-days.json").read_text())
            self.assertEqual(days["days"], ["2024-06-01"] * 3)
            self.assertEqual(days["validation_sha256"], audit["site_split_sha256"]["validation"][2])
            original = Path.read_bytes
            opened = []
            def read(path):
                opened.append(path.relative_to(root).as_posix())
                return original(path)
            with patch.object(Path, "read_bytes", read):
                train, val, _ = read_client_records(root, 2, 3, "validation", task="cfpb", partition_audit=audit)
            self.assertEqual(opened, ["node-2/train.jsonl", "node-2/validation.jsonl"])
            self.assertEqual([set(row) for row in train + val], [{"text", "label"}] * 9)
            with self.assertRaisesRegex(ValueError, "audit"):
                read_client_records(root, 2, 3, "validation", task="cfpb", partition_audit={**audit, "extra": 3})
            (root / "node-0/test.jsonl").write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                audit_company_files(root)
