"""Read ticket records and flag input problems without losing valid rows."""

import csv
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

REQUIRED_COLUMNS = ("ticket_id", "created_at", "resolved_at", "category", "priority")
PRIORITIES = {"high", "medium", "low"}
TICKET_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
ISO_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}")


def parse_timestamp(value: str) -> datetime:
    """Require an ISO time with an explicit UTC offset and normalize it to UTC."""
    if not ISO_TIMESTAMP.match(value):
        raise ValueError("expected an ISO timestamp with a time and UTC offset")
    result = datetime.fromisoformat(value.removesuffix("Z") + "+00:00"
                                    if value.endswith("Z") else value)
    if result.tzinfo is None:
        raise ValueError("timestamp needs an explicit UTC offset")
    try:
        return result.astimezone(timezone.utc)
    except OverflowError as error:
        # Near year 1 or 9999 the UTC value may not exist. Reject the row, not the file.
        raise ValueError("timestamp is out of range") from error


@dataclass(frozen=True)
class Ticket:
    ticket_id: str
    created_at: datetime
    resolved_at: datetime | None
    category: str
    priority: str


@dataclass(frozen=True)
class RejectedRow:
    line_number: int
    ticket_id: str
    reason: str


def parse_ticket(row: dict) -> Ticket:
    if None in row or any(value is None for value in row.values()):
        raise ValueError("row does not match the number of header columns")
    ticket_id = row["ticket_id"].strip()
    if not TICKET_ID.fullmatch(ticket_id):
        raise ValueError("missing or invalid ticket_id")
    category = row["category"].strip().casefold()
    if not category:
        raise ValueError("missing category")
    priority = row["priority"].strip().casefold()
    if priority not in PRIORITIES:
        raise ValueError("priority must be high, medium, or low")
    try:
        created_at = parse_timestamp(row["created_at"].strip())
    except ValueError as error:
        raise ValueError("invalid created_at") from error
    try:
        value = row["resolved_at"].strip()
        resolved_at = parse_timestamp(value) if value else None
    except ValueError as error:
        raise ValueError("invalid resolved_at") from error
    if resolved_at is not None and resolved_at < created_at:
        raise ValueError("resolution cannot precede creation")
    return Ticket(ticket_id, created_at, resolved_at, category, priority)


def load_tickets(path: Path) -> tuple[list[Ticket], list[RejectedRow]]:
    """Read a comma-delimited UTF-8 export. The first valid row for an ID wins."""
    tickets: list[Ticket] = []
    rejected: list[RejectedRow] = []
    seen: set[str] = set()

    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)):
            raise ValueError("CSV has duplicate column names")
        missing = [column for column in REQUIRED_COLUMNS if column not in headers]
        if missing:
            raise ValueError(f"missing required columns: {', '.join(missing)}")

        for row in reader:
            # Keep a useful ID in the error file without copying arbitrary input text.
            raw_id = (row.get("ticket_id") or "").strip()
            safe_id = raw_id if TICKET_ID.fullmatch(raw_id) else ""
            try:
                ticket = parse_ticket(row)
                if ticket.ticket_id in seen:
                    raise ValueError("duplicate ticket_id")
            except ValueError as error:
                rejected.append(RejectedRow(reader.line_num, safe_id, str(error)))
                continue
            tickets.append(ticket)
            seen.add(ticket.ticket_id)
    return tickets, rejected
