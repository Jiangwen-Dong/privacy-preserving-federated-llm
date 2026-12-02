"""Durable reservations for round updates under one fixed DP mechanism per site."""

import argparse
import hashlib
import json
import math
import os
import sqlite3
from contextlib import closing
from importlib.metadata import version
from pathlib import Path

from .privacy import training_epsilon

ACCOUNTANT_VERSION = version("dp-accounting")


def read_settings(connection):
    row = connection.execute("SELECT settings FROM scope WHERE id = 1").fetchone()
    if row is None:
        raise ValueError("Release journal is not enrolled")
    settings = json.loads(row[0])
    if settings.get("accountant_version") != ACCOUNTANT_VERSION:
        raise ValueError("Release journal requires its enrolled DP accountant version")
    return settings


def charged_steps(connection):
    return connection.execute(
        "SELECT COALESCE(SUM(steps), 0) FROM (SELECT MAX(through_step) AS steps FROM releases GROUP BY run_id)"
    ).fetchone()[0]


def epsilon(settings, steps):
    mechanism = settings["mechanism"]
    return training_epsilon(mechanism["dataset_size"], mechanism["batch_size"], mechanism["noise_multiplier"],
                            steps, mechanism["delta"]) if steps else 0.0


class ReleaseJournal:
    def __init__(self, path, binding, privacy, max_epsilon, *, initialize=False):
        self.path = Path(path).resolve()
        self.settings = {"binding": binding, "max_epsilon": max_epsilon, "accountant_version": ACCOUNTANT_VERSION,
                         "mechanism": {
            field: getattr(privacy, field) for field in ("dataset_size", "batch_size", "clip", "noise_multiplier", "delta")
        }}
        if not math.isfinite(max_epsilon) or max_epsilon <= 0:
            raise ValueError("Cumulative epsilon cap must be finite and positive")
        if initialize:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            os.close(os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
            with closing(self.connect()) as connection, connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute("CREATE TABLE scope (id INTEGER PRIMARY KEY CHECK (id = 1), settings TEXT NOT NULL)")
                connection.execute("CREATE TABLE runs (id TEXT PRIMARY KEY)")
                connection.execute("""CREATE TABLE releases (
                    run_id TEXT NOT NULL REFERENCES runs(id), round_no INTEGER NOT NULL,
                    through_step INTEGER NOT NULL, digest TEXT NOT NULL, PRIMARY KEY (run_id, round_no)
                )""")
                connection.execute("INSERT INTO scope VALUES (1, ?)", (json.dumps(self.settings, sort_keys=True),))
        with closing(self.connect()) as connection:
            if read_settings(connection) != self.settings:
                raise ValueError("Release journal scope, mechanism, or cumulative cap differs from the enrolled settings")

    def connect(self):
        connection = sqlite3.connect(f"{self.path.as_uri()}?mode=rw", uri=True)
        connection.execute("PRAGMA synchronous=FULL")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def begin_run(self, run_id):
        with closing(self.connect()) as connection, connection:
            inserted = connection.execute("INSERT OR IGNORE INTO runs (id) VALUES (?)", (run_id,))
            if not inserted.rowcount:
                raise ValueError("Release run ID was already claimed. Automatic restart and resend are disabled")

    def reserve(self, run_id, round_no, through_step, payload):
        digest = hashlib.sha256(payload).hexdigest()
        with closing(self.connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if not connection.execute("SELECT 1 FROM runs WHERE id = ?", (run_id,)).fetchone():
                raise ValueError("Release run ID must be claimed before training")
            existing = connection.execute(
                "SELECT through_step, digest FROM releases WHERE run_id = ? AND round_no = ?", (run_id, round_no)
            ).fetchone()
            if existing is not None:
                if existing != (through_step, digest):
                    raise ValueError("Release ID conflicts with its recorded steps or payload")
                return False

            previous = connection.execute(
                "SELECT round_no, through_step FROM releases WHERE run_id = ? ORDER BY round_no DESC LIMIT 1", (run_id,)
            ).fetchone()
            last_round, last_step = previous or (0, 0)
            if round_no != last_round + 1 or through_step <= last_step:
                raise ValueError("New reservations must advance the round and private step count")
            after = charged_steps(connection) + through_step - last_step
            bound = epsilon(self.settings, after)
            if not math.isfinite(bound) or bound > self.settings["max_epsilon"]:
                raise ValueError(f"Cumulative release budget exhausted at ε={bound:.6g}")
            connection.execute("INSERT INTO releases VALUES (?, ?, ?, ?)", (run_id, round_no, through_step, digest))
        return True


def reconcile(path):
    uri = f"{Path(path).resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.execute("BEGIN")
        settings = read_settings(connection)
        steps = charged_steps(connection)
        return {"binding": settings["binding"], "charged_steps": steps, "epsilon": epsilon(settings, steps),
                "delta": settings["mechanism"]["delta"], "max_epsilon": settings["max_epsilon"],
                "reservations": connection.execute("SELECT COUNT(*) FROM releases").fetchone()[0],
                "accountant_version": settings["accountant_version"]}


def main():
    parser = argparse.ArgumentParser(description="Recompute the cumulative DP bound for a site release journal.")
    parser.add_argument("journal", type=Path)
    print(json.dumps(reconcile(parser.parse_args().journal), indent=2))


if __name__ == "__main__":
    main()
