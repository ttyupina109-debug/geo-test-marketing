import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/geo-test-marketing/scripts"))
from ad_delivery import audit_ad_delivery


class AdDeliveryTest(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame([
            (date, geo, segment, spend, spend * 100, spend * 10)
            for date in pd.date_range("2026-01-01", periods=4)
            for geo in ("T", "C")
            for segment, spend in [
                ("search", 20 if geo == "T" and date.day > 2 else 10),
                ("video", 15), ("display", 5)]
        ], columns=["date", "geo", "campaign", "spend", "impressions", "clicks"])

    def audit(self, data, totals=None, plan=None):
        if plan is None:
            plan = {"treat": 20, "control": 10}
        return audit_ad_delivery(
            data, ["T"], ["C"], ("2026-01-01", "2026-01-02"),
            test=("2026-01-03", "2026-01-04"), dimensions=["campaign"],
            focus_column="campaign", focus_values=["search"], mix_tolerance=.05,
            spend_rel_tolerance=.1, unit_cost_rel_tolerance=.1,
            planned_daily_spend=plan, totals=totals)

    def totals(self, data):
        return data.groupby(["date", "geo"], as_index=False)[["spend", "impressions", "clicks"]].sum()

    def test_balanced_mix_with_planned_heavy_up(self):
        self.assertEqual(self.audit(self.rows, self.totals(self.rows))["status"], "ok")

    def test_equal_total_spend_hides_campaign_swap(self):
        changed = self.rows.copy()
        mask = changed.geo.eq("T") & changed.date.dt.day.gt(2) & changed.campaign.ne("search")
        changed.loc[mask, "campaign"] = changed.loc[mask, "campaign"].map({"video": "display", "display": "video"})
        self.assertEqual(self.audit(changed, self.totals(self.rows))["status"], "flag")

    def test_missing_segment_fails_reconciliation(self):
        self.assertEqual(self.audit(self.rows.iloc[:-1], self.totals(self.rows))["status"], "incomplete")

    def test_missing_totals_leaves_check_unverified(self):
        self.assertEqual(self.audit(self.rows)["status"], "unverified")

    def test_go_dark_flags_free_impressions_as_leakage(self):
        rows = self.rows.copy()
        mask = rows.geo.eq("T") & rows.date.dt.day.gt(2) & rows.campaign.eq("search")
        rows.loc[mask, ["spend", "clicks", "impressions"]] = (0, 0, 3)
        plan = {"treat": 0, "control": 10}
        self.assertEqual(self.audit(rows, self.totals(rows), plan)["status"], "flag")
        rows.loc[mask, "impressions"] = 0
        self.assertEqual(self.audit(rows, self.totals(rows), plan)["status"], "ok")


if __name__ == "__main__":
    unittest.main()
