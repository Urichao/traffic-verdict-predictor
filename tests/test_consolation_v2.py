import unittest
from qa.consolation_v2 import candidate


class Rules(unittest.TestCase):
    def test_positive(self):
        cases = [
            ("本院認非財產上損害，以30萬元為適當。", 300000),
            ("認慰撫金以10萬元為適當，逾此部分，不應准許。", 100000),
            ("本院認10萬元之非財產上損害過高，應核減為3萬元為適當。", 30000),
            ("兩造資產不予揭露，認精神慰撫金5萬元為適當。", 50000),
            ("本院認慰藉金數額為60,000元為適當。", 60000),
        ]
        for text, n in cases:
            with self.subTest(text=text):
                self.assertEqual(candidate(text)[0], n)

    def test_skip(self):
        for text in [
            "原告請求慰撫金10萬元。",
            "慰撫金10萬元，不應予准許。",
            "被告主張慰撫金應酌減為6萬元。",
            "原告各得慰撫金以3萬元為適當。",
            "侵害配偶權，非財產上損害以10萬元為適當。",
            "慰撫金無理由，醫療費以10萬元為適當。",
            "慰撫金以2萬元為適當。慰撫金以4萬元為適當。",
            "被告請求慰撫金酌減為3萬元。",
        ]:
            with self.subTest(text=text):
                self.assertIsNone(candidate(text)[0])
