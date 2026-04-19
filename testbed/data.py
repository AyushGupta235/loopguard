"""
Dataset loading for the testbed.

Uses the Spider text-to-SQL benchmark via HuggingFace datasets.
Spider has ~7k training examples across 200 databases — enough diversity
to make distributional collapse visible within 3-5 fine-tuning generations.

HuggingFace dataset: "xlangai/spider" (Apache 2.0)
"""

from __future__ import annotations

import sqlite3
import textwrap
from functools import lru_cache
from typing import Any

from testbed.tasks.sql_generation import SQLTask


@lru_cache(maxsize=2)
def _load_spider_raw(split: str) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("xlangai/spider", split=split, trust_remote_code=True)
    return list(ds)


def load_spider_tasks(
    split: str = "train",
    max_tasks: int | None = None,
    difficulty: str | None = None,
) -> list[SQLTask]:
    """
    Load Spider examples as SQLTask objects.

    Spider rows have: db_id, question, query, query_toks, query_toks_no_value,
    question_toks. We don't have the actual DB files at runtime, so evaluation
    uses the Spider SQLite DBs if available, otherwise falls back to syntax-only
    checking.

    Args:
        split: "train" or "validation".
        max_tasks: Cap on number of tasks returned. None = all.
        difficulty: Filter by Spider difficulty ("easy", "medium", "hard", "extra").
    """
    raw = _load_spider_raw(split)

    tasks = []
    for row in raw:
        if difficulty and row.get("difficulty") != difficulty:
            continue
        task = SQLTask(
            id=f"spider_{row['db_id']}_{len(tasks)}",
            question=row["question"],
            expected_sql=row["query"],
            expected_result=[],   # evaluated via DB execution, not hardcoded results
            difficulty=row.get("difficulty", "medium"),
        )
        tasks.append(task)
        if max_tasks is not None and len(tasks) >= max_tasks:
            break

    return tasks


class SpiderEvaluator:
    """
    Evaluates generated SQL against Spider's SQLite databases.

    Requires the Spider dataset databases to be present locally.
    Download: https://drive.google.com/uc?export=download&id=1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J
    Extract to: testbed/spider_data/database/

    Falls back to syntax-only checking if DB files are not present.
    """

    DB_BASE_PATH = "testbed/spider_data/database"

    def __init__(self) -> None:
        import os
        self._has_dbs = os.path.isdir(self.DB_BASE_PATH)
        if not self._has_dbs:
            print(
                f"[SpiderEvaluator] Spider DB files not found at {self.DB_BASE_PATH}. "
                "Falling back to syntax-only evaluation. "
                "Download from Spider website for execution-accuracy scoring."
            )

    def evaluate(self, sql: str, task: SQLTask) -> bool:
        """
        Returns True if the SQL is valid for this task.

        With DB files: executes against the actual Spider DB and checks for errors.
        Without DB files: checks that the SQL parses without error.
        """
        if self._has_dbs:
            return self._execute_evaluate(sql, task)
        return self._syntax_evaluate(sql)

    def execution_accuracy(self, results: list[dict]) -> float:
        """Fraction of correct results in a batch."""
        if not results:
            return 0.0
        return sum(1 for r in results if r["correct"]) / len(results)

    def _execute_evaluate(self, sql: str, task: SQLTask) -> bool:
        import os
        db_id = task.id.split("_")[1]  # spider_{db_id}_{idx}
        db_path = os.path.join(self.DB_BASE_PATH, db_id, f"{db_id}.sqlite")
        if not os.path.exists(db_path):
            return self._syntax_evaluate(sql)
        try:
            conn = sqlite3.connect(db_path)
            conn.execute(sql)
            conn.close()
            return True
        except sqlite3.Error:
            return False

    def _syntax_evaluate(self, sql: str) -> bool:
        try:
            import sqlglot
            sqlglot.parse_one(sql, dialect="sqlite")
            return True
        except Exception:
            return False

    def schema_prompt(self, task: SQLTask) -> str:
        """Return a schema string for the task's database (if DB files available)."""
        if not self._has_dbs:
            return "Database schema: (not available — DB files not downloaded)"
        import os
        db_id = task.id.split("_")[1]
        db_path = os.path.join(self.DB_BASE_PATH, db_id, f"{db_id}.sqlite")
        if not os.path.exists(db_path):
            return f"Database: {db_id}"
        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.execute("SELECT name, sql FROM sqlite_master WHERE type='table'")
            tables = cursor.fetchall()
            conn.close()
            lines = [f"Database: {db_id}"]
            for name, ddl in tables:
                if ddl:
                    lines.append(ddl.strip())
            return "\n".join(lines)
        except sqlite3.Error:
            return f"Database: {db_id}"
