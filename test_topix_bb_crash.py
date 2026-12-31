import unittest
import pandas as pd
from topix_bb_crash import evaluate, breadth


class TestCrash(unittest.TestCase):
    def setUp(self):
        days = pd.bdate_range("2025-01-01", periods=150)
        self.ix = pd.DataFrame(dict(O=101., L=99., C=100.), index=days)
        self.counts = pd.DataFrame(dict(n=100, below=0), index=days)
        self.counts.iloc[79, 1] = 4

    def step(self, end, prev=None):
        return evaluate(self.ix.iloc[:end], self.counts.iloc[:end], prev)

    def test_deadline(self):
        alert, msg = self.step(80)
        self.assertIn("警戒開始", msg)
        self.assertIsNone(self.step(80, alert)[1])
        self.ix.iloc[89] = [101, 100, 102]
        signal, msg = self.step(90, alert)
        self.assertIn("反転確認", msg)
        self.assertEqual(self.step(91, signal)[0]["state"]["age"], 0)
        self.ix.iloc[90:, 2] = [100 - i * .01 for i in range(60)]
        self.assertFalse(self.step(139)[0]["state"].get("exit_next"))
        self.assertIn("50営業日", self.step(140)[1])
        self.assertIn("仮想決済", self.step(141)[1])

    def test_expire(self):
        self.ix.iloc[90] = [101, 100, 102]
        self.assertIsNone(self.step(91)[1])

    def test_warnings_and_band(self):
        self.ix.iloc[80] = [101, 100, 102]
        self.ix.iloc[81] = [100, 93, 95]
        state, msg = self.step(82)
        self.assertEqual(msg.count("警告"), 2)
        self.assertNotIn("exit_next", state["state"])
        self.ix.iloc[82] = [100, 99, 110]
        self.assertIn("＋2σ到達", self.step(83, state)[1])

    def test_breadth(self):
        days = self.ix.index[:20]
        stocks = pd.DataFrame(dict(Date=days, Code="a", C=[100]*19+[90]))
        prices = pd.concat([stocks, stocks.assign(Code="b", C=100),
                            stocks.iloc[1:].assign(Code="c")])
        self.assertEqual(breadth(prices, set("abc"), days).iloc[-1].tolist(), [2, 1])
