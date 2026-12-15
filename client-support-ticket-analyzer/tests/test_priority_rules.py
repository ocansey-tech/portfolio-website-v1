"""Overdue targets, exact limits, the override, and the category breakdown."""

import unittest
from datetime import timedelta

from ticket_analyzer.data import PRIORITIES, Ticket, parse_timestamp
from ticket_analyzer.metrics import backlog_by_category, open_tickets_at, weekly_metrics
from ticket_analyzer.priority_rules import OVERDUE_TARGET_HOURS

# A Wednesday, so tickets a few days old still fall inside simple weekly checks.
CUTOFF = parse_timestamp("2026-12-16T00:00:00Z")


def open_ticket(priority, age, ticket_id="T1", category="billing"):
    return Ticket(ticket_id, CUTOFF - age, None, category, priority)


def snapshot_of(ticket, **options):
    [row] = open_tickets_at([ticket], CUTOFF, **options)
    return row


class PriorityTargetTests(unittest.TestCase):
    def test_targets_match_the_specification(self):
        self.assertEqual(OVERDUE_TARGET_HOURS, {"high": 24, "medium": 48, "low": 72})

    def test_every_accepted_priority_has_a_target(self):
        self.assertEqual(set(OVERDUE_TARGET_HOURS), PRIORITIES)

    def test_36_hours_is_overdue_for_high_but_not_for_medium_or_low(self):
        for priority, expected in (("high", True), ("medium", False), ("low", False)):
            with self.subTest(priority=priority):
                row = snapshot_of(open_ticket(priority, timedelta(hours=36)))
                self.assertIs(row.overdue, expected)

    def test_overdue_starts_exactly_at_the_target(self):
        second = timedelta(seconds=1)
        for priority, target in (("high", 24), ("medium", 48), ("low", 72)):
            limit = timedelta(hours=target)
            for age, expected in ((limit - second, False), (limit, True), (limit + second, True)):
                with self.subTest(priority=priority, age=age):
                    row = snapshot_of(open_ticket(priority, age))
                    self.assertIs(row.overdue, expected)
                    self.assertEqual(row.threshold_hours, target)

    def test_override_applies_one_target_to_every_priority(self):
        for priority in PRIORITIES:
            for age, expected in ((29, False), (30, True)):
                with self.subTest(priority=priority, age=age):
                    ticket = open_ticket(priority, timedelta(hours=age))
                    row = snapshot_of(ticket, overdue_hours=30)
                    self.assertIs(row.overdue, expected)
                    self.assertEqual(row.threshold_hours, 30)

    def test_weekly_totals_use_the_same_rule_as_the_ticket_list(self):
        age = timedelta(hours=36)
        tickets = [open_ticket("high", age, "T1"), open_ticket("low", age, "T2")]
        for override, expected in ((None, 1), (24, 2), (48, 0)):
            with self.subTest(override=override):
                [week] = weekly_metrics(tickets, CUTOFF, override, weeks=1)
                listed = open_tickets_at(tickets, CUTOFF, override)
                self.assertEqual(week.overdue_at_cutoff, expected)
                self.assertEqual(sum(row.overdue for row in listed), expected)


class CutoffTests(unittest.TestCase):
    def test_events_on_a_week_boundary_count_in_the_later_week_only(self):
        monday = parse_timestamp("2026-12-14T00:00:00Z")
        tickets = [
            Ticket("OPENS", monday, None, "billing", "low"),
            Ticket("CLOSES", monday - timedelta(hours=5), monday, "billing", "low"),
        ]
        earlier, later = weekly_metrics(tickets, CUTOFF, weeks=2)
        self.assertEqual((earlier.tickets_opened, earlier.tickets_resolved), (1, 0))
        self.assertEqual((later.tickets_opened, later.tickets_resolved), (1, 1))
        self.assertEqual((earlier.open_at_cutoff, later.open_at_cutoff), (1, 1))
        self.assertIsNone(earlier.avg_resolution_hours)
        self.assertEqual(later.avg_resolution_hours, 5)

    def test_events_at_the_snapshot_cutoff_wait_for_the_next_report(self):
        tickets = [
            Ticket("OPENS", CUTOFF, None, "billing", "low"),
            Ticket("CLOSES", CUTOFF - timedelta(hours=5), CUTOFF, "billing", "low"),
        ]
        [week] = weekly_metrics(tickets, CUTOFF, weeks=1)
        self.assertEqual((week.tickets_opened, week.tickets_resolved), (1, 0))
        self.assertEqual([row.ticket_id for row in open_tickets_at(tickets, CUTOFF)], ["CLOSES"])

    def test_backlog_includes_tickets_older_than_the_displayed_weeks(self):
        [week] = weekly_metrics([open_ticket("low", timedelta(days=90))], CUTOFF, weeks=1)
        self.assertEqual((week.tickets_opened, week.open_at_cutoff), (0, 1))


class CategoryTests(unittest.TestCase):
    def test_counts_and_order(self):
        rows = [
            open_ticket("low", timedelta(hours=1), "T1", "account"),
            open_ticket("low", timedelta(hours=1), "T2", "account"),
            open_ticket("high", timedelta(hours=30), "T3", "billing"),
            open_ticket("low", timedelta(hours=1), "T4", "access"),
        ]
        breakdown = backlog_by_category(open_tickets_at(rows, CUTOFF))
        self.assertEqual(
            [(row.category, row.open_tickets, row.overdue_tickets) for row in breakdown],
            [("billing", 1, 1), ("account", 2, 0), ("access", 1, 0)],
        )


if __name__ == "__main__":
    unittest.main()
