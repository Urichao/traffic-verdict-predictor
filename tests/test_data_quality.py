import io, contextlib
import unittest, tempfile, csv
from pathlib import Path
from qa.data_quality import FIELDS, check, run, duckdb

class AuditTest(unittest.TestCase):
    def setUp(self):
        self.r=dict.fromkeys(FIELDS)
        self.r.update(jid='TPEV,114,北簡,1,20260101,1',title='損害賠償(交通)',first_instance=True,injury_level=2,
                      facts_text='甲'*120,court_text='精神慰撫金以2萬元為適當。',main_text='被告應給付原告',awarded_amount=30000,awarded_consolation=20000)
    def test_pass(self):
        self.assertEqual(check(self.r,False,False)[0],'PASS')
    def test_review(self):
        for changes in [dict(injury_level=0),dict(awarded_consolation=None),dict(awarded_consolation=30000),dict(facts_text='本院認為'*40),dict(plaintiff_labor_loss_ratio=2),dict(court_text='原告請求精神慰撫金2萬元。')]:
            with self.subTest(changes=changes):
                self.assertEqual(check(self.r|changes,False,False)[0],'REVIEW')
    def test_exclude(self):
        for changes in [dict(first_instance=False),dict(awarded_consolation=None,court_text='')]:
            self.assertEqual(check(self.r|changes,False,False)[0],'EXCLUDE')
    def test_parquet(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'sample.parquet'
            with duckdb.connect() as db:
                db.sql('select '+','.join('? as '+k for k in FIELDS)+' from range(2)',params=list(self.r.values())).write_parquet(str(p))
            original=p.read_bytes()
            with contextlib.redirect_stdout(io.StringIO()):
                out=run(p,Path(d))
            with (out/'review.csv').open(encoding='utf-8-sig') as f:
                data=list(csv.DictReader(f))
            self.assertEqual(len(data),2)
            self.assertIn('JID重複',data[0]['原因'])
            self.assertIn('三段同文',data[1]['原因'])
            self.assertEqual(original,p.read_bytes())
