"""Rejected rows: the right reason, the right line, and no lost good rows."""

import tempfile
import unittest
from pathlib import Path

from ticket_analyzer.data import load_tickets

HEADER = "ticket_id,created_at,resolved_at,category,priority\n"
GOOD = "2026-12-01T00:00:00Z,,billing,low\n"


def load_text(text):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tickets.csv"
        path.write_text(text, encoding="utf-8")
        return load_tickets(path)


class ValidationTests(unittest.TestCase):
    def test_each_problem_gets_a_clear_reason(self):
        cases = {
            "T1,,,billing,low": "invalid created_at",
            "T1,2026-12-01T00:00:00,,billing,low": "invalid created_at",
            "T1,2026-13-01T00:00:00Z,,billing,low": "invalid created_at",
            "T1,0001-01-01T00:00:00+01:00,,billing,low": "invalid created_at",
            "T1,2026-12-01T00:00:00Z,soon,billing,low": "invalid resolved_at",
            "T1,2026-12-01T00:00:00Z,2026-11-30T23:59:59Z,billing,low":
                "resolution cannot precede creation",
            "T1,2026-12-01T00:00:00Z,, ,low": "missing category",
            "T1,2026-12-01T00:00:00Z,,billing,": "priority must be high, medium, or low",
            "T1,2026-12-01T00:00:00Z,,billing,urgent": "priority must be high, medium, or low",
            "T1,2026-12-01T00:00:00Z,,billing": "row does not match the number of header columns",
        }
        for line, reason in cases.items():
            with self.subTest(line=line):
                tickets, rejected = load_text(f"{HEADER}{line}\nT2,{GOOD}")
                self.assertEqual([ticket.ticket_id for ticket in tickets], ["T2"])
                self.assertEqual(
                    [(row.line_number, row.ticket_id, row.reason) for row in rejected],
                    [(2, "T1", reason)],
                )

    def test_unsafe_ticket_id_is_not_copied_to_the_report(self):
        _, [row] = load_text(f"{HEADER}=HYPERLINK(1),{GOOD}")
        self.assertEqual((row.ticket_id, row.reason), ("", "missing or invalid ticket_id"))

    def test_first_valid_record_wins(self):
        tickets, rejected = load_text(
            HEADER
            + "T1,not-a-date,,first,low\n"
            + "T1,2026-12-01T00:00:00Z,,second,low\n"
            + "T1,2026-12-02T00:00:00Z,,third,low\n"
        )
        self.assertEqual([ticket.category for ticket in tickets], ["second"])
        self.assertEqual(
            [(row.line_number, row.reason) for row in rejected],
            [(2, "invalid created_at"), (4, "duplicate ticket_id")],
        )

    def test_resolution_at_the_moment_of_creation_is_allowed(self):
        tickets, rejected = load_text(
            HEADER + "T1,2026-12-01T01:00:00+01:00,2026-12-01T00:00:00Z,billing,low\n"
        )
        self.assertEqual((len(tickets), rejected), (1, []))


if __name__ == "__main__":
    unittest.main()
