import hashlib
import tempfile
import unittest
import zipfile
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from fedllm.cfpb import COMPANIES, eligible_candidates, first_occurrences
from fedllm.cfpb_inventory import aggregate_counts, dated_rows, read_archive


class InventoryTests(unittest.TestCase):
    def test_date_gate_skips_sealed_fields_and_deduplicates_across_windows(self):
        # The sentinel deliberately contains no narrative, label, ID or company.
        sealed = {"Date received": "2024-07-15"}
        def row(day, row_id, text, company=COMPANIES[0]):
            return {"Date received": day, "Complaint ID": str(row_id), "Consumer complaint narrative": text,
                    "Product": "Mortgage", "Company": company}

        seen_ids, seen_templates = set(), set()
        history = [sealed, row("2024-04-01", 1, "Bill 123", "External company")]
        records = eligible_candidates(history, date(2024, 4, 1), date(2024, 7, 1), external_before=date(2024, 6, 1))
        self.assertEqual(len(list(first_occurrences(records, seen_ids, seen_templates))), 1)
        start, stop = date(2024, 8, 1), date(2024, 9, 1)
        rows = [row("2024-08-06", 8, "Fee XX", COMPANIES[1]), row("2024-08-06", 7, "Fee 456"),
                row("2024-08-05", 4, "Bill 789"), row("2024-08-05", 1, "New template"),
                row("2024-08-02", 3, "Excluded bank", "External company")]
        kept = list(first_occurrences(eligible_candidates(rows, start, stop), seen_ids, seen_templates))
        self.assertEqual([(r[1], r[2]) for r in kept], [(7, COMPANIES[0])])
        later = [row("2024-09-15", 99, "Fee 890", COMPANIES[2])]
        self.assertEqual(list(first_occurrences(eligible_candidates(later, stop, date(2024, 10, 1)),
                                                seen_ids, seen_templates)), [])

    def test_calendar_preserves_zeros_and_input_coverage(self):
        start, stop = date(2024, 8, 31), date(2024, 9, 3)
        counts = Counter({(start, COMPANIES[0], 0): 2, (start, COMPANIES[1], 2): 1,
                          (start, COMPANIES[2], 2): 1, (stop - timedelta(days=1), COMPANIES[1], 1): 3})
        report = aggregate_counts(counts, {start, stop - timedelta(days=1)}, start, stop)
        self.assertEqual(report["all_companies_active_days"], 1)
        self.assertEqual(report["raw_dates_missing"], ["2024-09-01"])
        self.assertEqual(report["monthly_counts"]["2024-09"], [[0, 0, 0], [0, 3, 0], [0, 0, 0]])
        self.assertEqual(report["per_company"][1]["active_days"], 2)
        with self.assertRaisesRegex(ValueError, "Unexpected receipt date"):
            list(dated_rows([{"Date received": stop.isoformat()}], start, stop, set(), Counter()))
        source_counts = Counter()
        structured = {"Date received": start.isoformat(), "Company": COMPANIES[0],
                      "Product": "Mortgage", "Consumer complaint narrative": " "}
        self.assertEqual(list(dated_rows([structured], start, stop, set(), source_counts)), [structured])
        self.assertEqual(source_counts, Counter({(start, COMPANIES[0], "structured"): 1}))

    def test_archive_digest_checked_before_csv_fields(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "example.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("sample.csv", "Date received,Product\n2024-08-01,Mortgage\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                list(read_archive(path, "0" * 64))
            with self.assertRaisesRegex(ValueError, "columns"):
                list(read_archive(path, hashlib.sha256(path.read_bytes()).hexdigest()))
