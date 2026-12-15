"""Compute weekly flow and backlog as of a fixed, exclusive cutoff."""

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from statistics import mean

from .data import Ticket
from .priority_rules import is_overdue, overdue_threshold

WEEK = timedelta(days=7)


@dataclass(frozen=True)
class OpenTicket:
    ticket_id: str
    category: str
    priority: str
    age_hours: float
    threshold_hours: float
    overdue: bool


@dataclass(frozen=True)
class CategoryBacklog:
    category: str
    open_tickets: int
    overdue_tickets: int


@dataclass(frozen=True)
class WeeklyMetrics:
    week_start_utc: str
    cutoff_utc: str
    partial_week: bool
    tickets_opened: int
    tickets_resolved: int
    open_at_cutoff: int
    overdue_at_cutoff: int
    avg_resolution_hours: float | None
    on_time_resolved: int
    on_time_pct: float | None

def hours(duration: timedelta) -> float:
    return duration.total_seconds() / 3600


def open_tickets_at(
    tickets: list[Ticket], cutoff: datetime, overdue_hours: float | None = None
) -> list[OpenTicket]:
    """Exclude events at the cutoff so each event belongs to one interval.

    Each ticket uses its priority's target unless overdue_hours overrides them all.
    """
    snapshot = []
    for ticket in tickets:
        if ticket.created_at >= cutoff:
            continue
        if ticket.resolved_at is not None and ticket.resolved_at < cutoff:
            continue
        age = hours(cutoff - ticket.created_at)
        threshold = overdue_threshold(ticket.priority, overdue_hours)
        snapshot.append(OpenTicket(
            ticket.ticket_id, ticket.category, ticket.priority,
            age, threshold, is_overdue(age, threshold),
        ))
    return sorted(snapshot, key=lambda item: (-item.age_hours, item.ticket_id))


def backlog_by_category(snapshot: list[OpenTicket]) -> list[CategoryBacklog]:
    """Count the open-ticket list by category, with the most overdue first."""
    open_counts = Counter(item.category for item in snapshot)
    overdue_counts = Counter(item.category for item in snapshot if item.overdue)
    rows = [
        CategoryBacklog(category, count, overdue_counts[category])
        for category, count in open_counts.items()
    ]
    return sorted(rows, key=lambda row: (-row.overdue_tickets, -row.open_tickets, row.category))


def monday_of(timestamp: datetime) -> datetime:
    date_utc = timestamp.astimezone(timezone.utc).date()
    monday = date_utc - timedelta(days=date_utc.weekday())
    return datetime.combine(monday, time.min, tzinfo=timezone.utc)


def weekly_metrics(
    tickets: list[Ticket], as_of: datetime, overdue_hours: float | None = None,
    weeks: int = 4,
) -> list[WeeklyMetrics]:
    """Return a bounded calendar-week view. Older open tickets still count."""
    this_monday = monday_of(as_of)
    # At exactly midnight on Monday there are no observations in the new week.
    last_week = this_monday - WEEK if as_of == this_monday else this_monday
    first_week = last_week - WEEK * (weeks - 1)
    results = []

    for index in range(weeks):
        start = first_week + index * WEEK
        cutoff = min(start + WEEK, as_of)
        opened = sum(start <= ticket.created_at < cutoff for ticket in tickets)
        resolution_times = []
        on_time_resolved = 0

        for ticket in tickets:
            resolved = ticket.resolved_at
            if resolved is None or not start <= resolved < cutoff:
                continue

            elapsed = hours(resolved - ticket.created_at)
            resolution_times.append(elapsed)
            target = overdue_threshold(ticket.priority, overdue_hours)

            if elapsed < target:
                on_time_resolved += 1

        snapshot = open_tickets_at(tickets, cutoff, overdue_hours)
        results.append(WeeklyMetrics(
            start.date().isoformat(),
            cutoff.isoformat(),
            cutoff < start + WEEK,
            opened,
            len(resolution_times),
            len(snapshot),
            sum(item.overdue for item in snapshot),
            round(mean(resolution_times), 2) if resolution_times else None,
            on_time_resolved,
            round(100 * on_time_resolved / len(resolution_times), 2) if resolution_times else None,
        ))
    return results
