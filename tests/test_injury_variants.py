import unittest
from parsing.extract_rules import extract_features


class InjuryVariants(unittest.TestCase):
    def test_variants(self):
        cases = [
            ("原告受有膝部挫（扭）傷。", 1),
            ("原告受有創傷性蜘蛛網膜下出血。", 3),
            ("原告受有頭部外傷併硬膜下血腫。", 3),
            ("原告未受有挫（扭）傷。", 0),
            ("被告受有硬膜下血腫。", 0),
            ("原告未診斷為硬膜下血腫。", 0),
            ("原告受有疑似硬膜下血腫。", 0),
            ("原告請求精神慰撫金，詳見附件。", 0),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(extract_features(text)["injury_level"], expected)
