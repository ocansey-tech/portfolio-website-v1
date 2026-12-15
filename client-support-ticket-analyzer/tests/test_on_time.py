from pathlib import Path
import unittest

from ticket_analyzer.data import load_tickets, parse_timestamp
from ticket_analyzer.metrics import weekly_metrics


class OnTimeTests(unittest.TestCase):
    def test_only_one_of_two_tickets_finished_on_time(self):
        tickets, _ = load_tickets(Path("data/practice_resolution_targets.csv"))
        pair = [ticket for ticket in tickets if ticket.ticket_id in {"P01", "P02"}]
        cutoff = parse_timestamp("2026-12-14T00:00:00Z")
        week = weekly_metrics(pair, cutoff, weeks=1)[0]

        self.assertEqual(week.tickets_resolved, 2)
        self.assertEqual(week.on_time_resolved, 1)