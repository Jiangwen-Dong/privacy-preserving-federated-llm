import sqlite3
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from fedllm.__main__ import reserve_round_update
from fedllm.privacy import PrivacyLedger
from fedllm.release_journal import ReleaseJournal, reconcile


class ReleaseJournalTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "node-0.sqlite3"
        self.privacy = PrivacyLedger(96, 4, 1.0, 1.0, 1e-5)

    def journal(self, steps=4, *, initialize=False):
        return ReleaseJournal(self.path, {"site_rank": 0}, self.privacy, self.privacy.epsilon_after(steps),
                              initialize=initialize)

    def test_requires_enrollment_and_retains_charge_across_runs(self):
        with self.assertRaises(sqlite3.OperationalError):
            self.journal()
        self.assertFalse(self.path.exists())
        journal = self.journal(initialize=True)
        journal.begin_run("first")
        self.assertTrue(journal.reserve("first", 1, 2, b"first update"))
        self.assertTrue(journal.reserve("first", 2, 3, b"second update"))
        with self.assertRaises(FileExistsError):
            self.journal(initialize=True)
        with self.assertRaisesRegex(ValueError, "differs from the enrolled settings"):
            self.journal(steps=5)
        reopened = self.journal()
        with self.assertRaisesRegex(ValueError, "already claimed"):
            reopened.begin_run("first")
        self.assertFalse(reopened.reserve("first", 2, 3, b"second update"))
        with self.assertRaisesRegex(ValueError, "conflicts"):
            reopened.reserve("first", 2, 3, b"changed update")
        reopened.begin_run("second")
        self.assertTrue(reopened.reserve("second", 1, 1, b"fresh update"))
        with self.assertRaisesRegex(ValueError, "budget exhausted"):
            reopened.reserve("second", 2, 2, b"beyond the cap")
        self.assertEqual(reconcile(self.path)["charged_steps"], 4)
        self.assertEqual(reconcile(self.path)["epsilon"], self.privacy.epsilon_after(4))

    def test_competing_runs_cannot_spend_the_same_budget(self):
        journal = self.journal(steps=1, initialize=True)
        for run_id in ("first", "second"):
            journal.begin_run(run_id)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(journal.reserve, run_id, 1, 1, b"update") for run_id in ("first", "second")]
            results = [future.exception() for future in futures]
        self.assertEqual(results.count(None), 1)
        self.assertIn("budget exhausted", str(next(error for error in results if error is not None)))
        self.assertEqual(reconcile(self.path)["charged_steps"], 1)

    def test_abrupt_exit_before_and_after_delivery_preserves_reservations(self):
        self.journal(steps=2, initialize=True)
        script = """
import os, sys
from fedllm.privacy import PrivacyLedger
from fedllm.release_journal import ReleaseJournal
path, run_id = sys.argv[1:]
privacy = PrivacyLedger(96, 4, 1.0, 1.0, 1e-5)
journal = ReleaseJournal(path, {'site_rank': 0}, privacy, privacy.epsilon_after(2))
journal.begin_run(run_id)
assert journal.reserve(run_id, 1, 1, b'payload')
if run_id == 'after':
    os.write(1, b'payload')
os._exit(23)
"""
        for run_id, received in (("before", b""), ("after", b"payload")):
            worker = subprocess.run([sys.executable, "-c", script, str(self.path), run_id], capture_output=True)
            self.assertEqual(worker.returncode, 23, worker.stderr)
            self.assertEqual(worker.stdout, received)
        self.assertEqual(reconcile(self.path)["charged_steps"], 2)
        reopened = self.journal(steps=2)
        reopened.begin_run("third")
        with self.assertRaisesRegex(ValueError, "budget exhausted"):
            reopened.reserve("third", 1, 1, b"payload")

    def test_send_guard_blocks_failed_reservation_and_peer_veto(self):
        send = Mock()
        journal = Mock()
        update = torch.ones(2)
        for error in (sqlite3.OperationalError("write failed"), ValueError("budget exhausted"), None):
            journal.reserve.side_effect = error
            journal.reserve.return_value = False
            with patch("fedllm.__main__.dist.all_reduce"), self.assertRaises((ValueError, sqlite3.Error)):
                reserve_round_update(journal, "run", 1, 1, update)
                send(update)
        journal.reserve.return_value = True
        with patch("fedllm.__main__.dist.all_reduce", side_effect=lambda ready, **kwargs: ready.zero_()):
            with self.assertRaisesRegex(ValueError, "peer"):
                reserve_round_update(journal, "run", 1, 1, update)
                send(update)
        send.assert_not_called()


if __name__ == "__main__":
    unittest.main()
