import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from qa.data_quality import FIELDS, check, run


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.r = dict.fromkeys(FIELDS)
        self.r.update(
            jid="TPEV,114,北簡,1,20260101,1",
            date="20260101",
            title="損害賠償(交通)",
            first_instance=True,
            injury_level=2,
            facts_text="甲" * 120,
            court_text="精神慰撫金以2萬元為適當。",
            main_text="被告應給付原告",
            awarded_amount=30000,
            awarded_consolation=20000,
        )

    def test_pass(self):
        self.assertEqual(check(self.r, False, False)[0], "PASS")

    def test_review(self):
        for changes in [
            dict(injury_level=0),
            dict(awarded_consolation=None),
            dict(awarded_consolation=30000),
            dict(facts_text="本院認為" * 40),
            dict(plaintiff_labor_loss_ratio=2),
            dict(court_text="原告請求精神慰撫金2萬元。"),
            dict(facts_text="侵害配偶權" + "甲" * 120),
        ]:
            with self.subTest(changes=changes):
                self.assertEqual(check(self.r | changes, False, False)[0], "REVIEW")

    def test_exclude(self):
        for changes in [
            dict(first_instance=False),
            dict(awarded_consolation=None, court_text=""),
        ]:
            self.assertEqual(check(self.r | changes, False, False)[0], "EXCLUDE")

    def test_claim_amount_sanity_cap(self):
        from parsing.extract_rules import extract_claim_amount

        self.assertEqual(
            extract_claim_amount("原告聲明被告應給付304914830000元，共計新臺幣324萬元。"),
            3_240_000,
        )
        self.assertIsNone(extract_claim_amount("被告應給付2599340000元。"))

    def test_parquet(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "sample.parquet"
            pd.DataFrame([self.r, self.r]).to_parquet(p, index=False)
            original = p.read_bytes()
            with contextlib.redirect_stdout(io.StringIO()):
                out = run(p, Path(d))
            with (out / "review.csv").open(encoding="utf-8-sig") as f:
                data = list(csv.DictReader(f))
            self.assertEqual(len(data), 2)
            self.assertIn("JID重複", data[0]["原因"])
            self.assertIn("三段同文", data[1]["原因"])
            self.assertTrue((out / "months.csv").exists())
            self.assertEqual(original, p.read_bytes())
