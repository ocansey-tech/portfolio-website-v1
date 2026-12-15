import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ticket_analyzer.data import load_tickets, parse_timestamp
from ticket_analyzer.metrics import open_tickets_at, weekly_metrics

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "data" / "support_tickets.csv"
AS_OF = parse_timestamp("2026-12-15T00:00:00Z")


class InputTests(unittest.TestCase):
    def test_fixture_accepts_18_and_rejects_6(self):
        tickets, rejected = load_tickets(FIXTURE)
        self.assertEqual((len(tickets), len(rejected)), (18, 6))
        self.assertEqual(rejected[0].reason, "duplicate ticket_id")
        self.assertEqual(rejected[-1].reason, "missing or invalid ticket_id")
        self.assertEqual(len({ticket.ticket_id for ticket in tickets}), 18)

    def test_timestamp_normalizes_an_offset(self):
        self.assertEqual(parse_timestamp("2026-12-14T20:00:00-04:00"), AS_OF)

    def test_timestamp_must_include_an_explicit_offset(self):
        for value in ("2026-12-15", "2026-12-15T00:00:00", "not-a-date"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_timestamp(value)

    def test_missing_header_is_a_file_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            path.write_text("ticket_id,category\nT1,billing\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing required columns"):
                load_tickets(path)

    def test_wrong_number_of_cells_rejects_only_that_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            path.write_text(
                "ticket_id,created_at,resolved_at,category,priority\n"
                "T1,2026-12-01T00:00:00Z,,billing,high,extra\n"
                "T2,2026-12-02T00:00:00Z,,billing,low\n",
                encoding="utf-8",
            )
            tickets, rejected = load_tickets(path)
            self.assertEqual([ticket.ticket_id for ticket in tickets], ["T2"])
            self.assertIn("header columns", rejected[0].reason)


class MetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tickets, _ = load_tickets(FIXTURE)

    def test_expected_weekly_scores(self):
        rows = weekly_metrics(self.tickets, AS_OF, 48)
        actual = [
            (row.tickets_opened, row.tickets_resolved, row.open_at_cutoff,
             row.overdue_at_cutoff, row.avg_resolution_hours)
            for row in rows
        ]
        self.assertEqual(actual, [(3, 1, 3, 2, 4.0), (5, 4, 4, 4, 48.5),
                                  (6, 3, 7, 4, 57.33), (2, 2, 7, 6, 25.0)])
        self.assertEqual([row.partial_week for row in rows], [False, False, False, True])

    def test_open_across_cutoff_and_exact_overdue_threshold(self):
        snapshot = {row.ticket_id: row for row in open_tickets_at(self.tickets, AS_OF, 48)}
        self.assertTrue(snapshot["T014"].overdue)
        self.assertEqual(snapshot["T014"].age_hours, 48)
        self.assertIn("T017", snapshot)  # Resolved precisely at the exclusive cutoff.
        self.assertNotIn("T018", snapshot)  # Opens after the cutoff.
        self.assertFalse(snapshot["T016"].overdue)

    def test_monday_at_midnight_does_not_create_an_empty_new_week(self):
        monday = parse_timestamp("2026-12-14T00:00:00Z")
        [row] = weekly_metrics(self.tickets, monday, 48, weeks=1)
        self.assertEqual(row.week_start_utc, "2026-12-07")
        self.assertFalse(row.partial_week)

    def test_average_is_absent_when_there_are_no_resolutions(self):
        [row] = weekly_metrics([], AS_OF, 48, weeks=1)
        self.assertEqual(row.tickets_resolved, 0)
        self.assertIsNone(row.avg_resolution_hours)


class CLITests(unittest.TestCase):
    def run_tool(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "ticket_analyzer", str(FIXTURE), "--as-of",
             "2026-12-15T00:00:00Z", *args],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )

    def test_cli_writes_readable_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self.run_tool("--out-dir", tmp)
            self.assertEqual(run.returncode, 0, run.stderr)
            root = Path(tmp)
            self.assertEqual(
                sorted(path.name for path in root.iterdir()),
                ["open_tickets.csv", "rejected_rows.csv", "summary.md", "weekly_metrics.csv"],
            )
            with (root / "open_tickets.csv").open(newline="", encoding="utf-8") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 7)
            self.assertIn("Overdue tickets at cutoff: 6", (root / "summary.md").read_text(encoding="utf-8"))

    def test_cli_rejects_invalid_threshold(self):
        for value in ("0", "nan", "inf"):
            with self.subTest(value=value):
                run = self.run_tool("--overdue-hours", value)
                self.assertEqual(run.returncode, 2)
                self.assertIn("finite, positive number", run.stderr)


if __name__ == "__main__":
    unittest.main()
