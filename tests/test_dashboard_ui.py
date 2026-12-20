import unittest

import pandas as pd

import app


class OverviewDashboardUITests(unittest.TestCase):
    def test_removed_overview_charts_are_absent_and_refresh_remains(self):
        components = list(app.demo.blocks.values())
        labels = [getattr(component, "label", None) for component in components]
        values = [getattr(component, "value", None) for component in components]

        self.assertFalse(any(isinstance(component, (app.gr.BarPlot, app.gr.LinePlot)) for component in components))
        self.assertNotIn("Issue status", labels)
        self.assertNotIn("Regional distribution", labels)
        self.assertNotIn("Monthly issue trend", labels)
        self.assertIn("Refresh dashboard", values)
        self.assertIn("Calculate analytics", values)

    def test_remaining_dashboard_metrics_and_analytics_callbacks_still_work(self):
        frame = pd.DataFrame({
            "issue_id": ["A", "B"],
            "reported_at": pd.to_datetime(["2026-08-01", "2026-08-02"]),
            "region": ["North", "South"],
            "team": ["IT", "Ops"],
            "issue_category": ["Access", "Network"],
            "priority": ["High", "Low"],
            "status": ["Resolved", "Open"],
            "resolution_time_hours": [3.0, None],
            "issue_description": ["Example A", "Example B"],
        })

        overview = app.overview_dashboard(frame)
        self.assertIn("TOTAL ISSUES", overview)
        self.assertIn("UNRESOLVED ISSUES", overview)
        self.assertIn("RESOLVED ISSUES", overview)
        self.assertIn("Operational summary", overview)

        analytics_output = app.dashboard(frame)
        self.assertEqual(len(analytics_output), 4)
        self.assertEqual(analytics_output[1].to_dict("records"), [
            {"Status": "Open", "Issues": 1}, {"Status": "Resolved", "Issues": 1},
        ])
        self.assertEqual(set(analytics_output[2]["Region"]), {"North", "South"})
        self.assertEqual(analytics_output[3].iloc[0]["Issues"], 2)


if __name__ == "__main__":
    unittest.main()
