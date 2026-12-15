"""Run the real command and check the files a support lead would open."""

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "support_tickets.csv"
REPORTS = ("weekly_metrics.csv", "open_tickets.csv", "rejected_rows.csv", "summary.md")


def run_tool(input_csv, out_dir, *options):
    return subprocess.run(
        [sys.executable, "-m", "ticket_analyzer", str(input_csv),
         "--as-of", "2026-12-15T00:00:00Z", "--out-dir", str(out_dir), *options],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class ReportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.out = self.tmp / "reports"

    def run_ok(self, input_csv, *options):
        run = run_tool(input_csv, self.out, *options)
        self.assertEqual(run.returncode, 0, run.stderr)
        return run

    def test_open_ticket_rows_show_why_each_ticket_was_flagged(self):
        run = self.run_ok(SAMPLE)
        self.assertIn("18 valid, 6 rejected", run.stdout)
        rows = read_rows(self.out / "open_tickets.csv")
        self.assertEqual(
            [(row["ticket_id"], row["priority"], row["age_hours"],
              row["threshold_hours"], row["overdue"]) for row in rows],
            [("T001", "medium", "591.0", "48.0", "True"),
             ("T004", "low", "396.0", "72.0", "True"),
             ("T008", "medium", "250.0", "48.0", "True"),
             ("T012", "high", "112.0", "24.0", "True"),
             ("T017", "medium", "54.0", "48.0", "True"),
             ("T014", "high", "48.0", "24.0", "True"),
             ("T016", "low", "11.0", "72.0", "False")],
        )

    def test_saved_examples_match_a_fresh_run(self):
        self.run_ok(SAMPLE)
        for name in REPORTS:
            with self.subTest(report=name):
                # read_text treats Windows and Linux line endings the same.
                fresh = (self.out / name).read_text(encoding="utf-8")
                saved = (ROOT / "example_output" / name).read_text(encoding="utf-8")
                self.assertEqual(fresh, saved)

    def test_override_reproduces_the_starter_weekly_totals(self):
        self.run_ok(SAMPLE, "--overdue-hours", "48")
        weeks = read_rows(self.out / "weekly_metrics.csv")
        self.assertEqual([row["overdue_at_cutoff"] for row in weeks], ["2", "4", "4", "6"])
        thresholds = {row["threshold_hours"] for row in read_rows(self.out / "open_tickets.csv")}
        self.assertEqual(thresholds, {"48.0"})
        self.assertIn("at least 48 elapsed hours", (self.out / "summary.md").read_text(encoding="utf-8"))

    def test_summary_category_table(self):
        self.run_ok(SAMPLE)
        summary = (self.out / "summary.md").read_text(encoding="utf-8")
        self.assertIn("| technical | 4 | 3 |\n| account | 2 | 2 |\n| billing | 1 | 1 |\n", summary)
        self.assertIn("(high 24, medium 48, low 72)", summary)

    def test_odd_category_text_cannot_break_the_reports(self):
        path = self.tmp / "odd.csv"
        path.write_text(
            "ticket_id,created_at,resolved_at,category,priority\n"
            'T1,2026-12-14T00:00:00Z,,"=1+1|a\nb",low\n', encoding="utf-8",
        )
        self.run_ok(path)
        self.assertIn("| =1+1\\|a b | 1 | 0 |", (self.out / "summary.md").read_text(encoding="utf-8"))
        [row] = read_rows(self.out / "open_tickets.csv")
        self.assertTrue(row["category"].startswith("'="))

    def test_no_tickets_still_gives_a_readable_report(self):
        path = self.tmp / "empty.csv"
        path.write_text("ticket_id,created_at,resolved_at,category,priority\n", encoding="utf-8")
        self.run_ok(path)
        self.assertIn("No tickets were open", (self.out / "summary.md").read_text(encoding="utf-8"))
        weeks = read_rows(self.out / "weekly_metrics.csv")
        self.assertEqual([row["avg_resolution_hours"] for row in weeks], [""] * 4)

    def test_file_problems_give_one_clear_error_and_no_reports(self):
        no_priority = self.tmp / "no_priority.csv"
        no_priority.write_text("ticket_id,created_at,resolved_at,category\n", encoding="utf-8")
        cases = (
            (self.tmp / "nowhere.csv", "input file not found"),
            (no_priority, "missing required columns: priority"),
        )
        for path, message in cases:
            with self.subTest(path=path.name):
                run = run_tool(path, self.out)
                self.assertEqual(run.returncode, 2)
                self.assertIn(message, run.stderr)
                self.assertNotIn("Traceback", run.stderr)
                self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
