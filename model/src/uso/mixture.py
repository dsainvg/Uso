"""Shuffle source rows on disk, enforcing document identity and per-slice quotas."""

import json
import random
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from .storage import rows

QUOTAS = {
    "finance": 150000,
    "temporal": 80000,
    "decisions": 100000,
    "estimation": 100000,
    "composites": 70000,
}


def mixture(recipe, split, seed):
    plan = json.loads(Path(recipe).read_text(encoding="utf8"))
    rng = random.Random(seed)
    with (
        tempfile.TemporaryDirectory() as folder,
        closing(sqlite3.connect(Path(folder) / "rows.db")) as db,
    ):
        db.execute(
            "CREATE TABLE corpus (source TEXT, id TEXT, slice TEXT, shuffle INTEGER, row TEXT, PRIMARY KEY(source,id))"
        )
        for family, settings in plan.items():
            if family not in QUOTAS:
                raise ValueError(f"Unknown slice {family}")
            for file in settings["files"]:
                for r in rows(Path(recipe).parent / file):
                    if r["split"] != split:
                        raise ValueError("Split mismatch in recipe")
                    db.execute(
                        "INSERT INTO corpus VALUES (?, ?, ?, ?, ?)",
                        (
                            r["source"],
                            r["source_id"],
                            family,
                            rng.randrange(2**63),
                            json.dumps(r),
                        ),
                    )
        db.execute("CREATE TEMP TABLE selected (shuffle INTEGER, row TEXT)")
        for family, settings in plan.items():
            n = settings.get("count", QUOTAS[family])
            if (
                db.execute(
                    "SELECT count(*) FROM corpus WHERE slice=?", (family,)
                ).fetchone()[0]
                < n
            ):
                raise ValueError(
                    f"Insufficient distinct rows for {family} quota of {n}"
                )
            db.execute(
                "INSERT INTO selected SELECT shuffle, row FROM corpus WHERE slice=? ORDER BY shuffle LIMIT ?",
                (family, n),
            )
        for (record,) in db.execute("SELECT row FROM selected ORDER BY shuffle"):
            yield json.loads(record)
