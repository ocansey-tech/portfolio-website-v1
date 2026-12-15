"""Run with python -m ticket_analyzer INPUT --as-of UTC_TIMESTAMP."""

import argparse
import csv
import math
from dataclasses import asdict, fields
from pathlib import Path

from .data import RejectedRow, load_tickets, parse_timestamp
from .metrics import (
    OpenTicket, WeeklyMetrics, backlog_by_category, open_tickets_at, weekly_metrics,
)
from .priority_rules import OVERDUE_TARGET_HOURS


def write_csv(path: Path, row_type, records: list) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[field.name for field in fields(row_type)])
        writer.writeheader()
        for row in records:
            values = asdict(row)
            if "age_hours" in values:
                values["age_hours"] = round(values["age_hours"], 2)
            if "category" in values:
                # Keep category values from being interpreted as formulas in spreadsheets.
                category = values["category"]
                if category.startswith(("=", "+", "-", "@")):
                    values["category"] = "'" + category
            writer.writerow(values)


def describe_overdue_rule(overdue_hours: float | None) -> str:
    if overdue_hours is not None:
        return f"still open at cutoff and age at least {overdue_hours:g} elapsed hours"
    targets = ", ".join(f"{name} {hours:g}" for name, hours in OVERDUE_TARGET_HOURS.items())
    return f"still open at cutoff and age at least the priority's target in elapsed hours ({targets})"


def markdown_cell(text: str) -> str:
    """Stop a pipe or line break in the input from splitting a table row."""
    return " ".join(text.split()).replace("\\", "\\\\").replace("|", "\\|")


def write_summary(path: Path, as_of, overdue_hours, accepted, rejected, weeks, snapshot) -> None:
    lines = [
        "# Client Support Ticket Report", "",
        f"Snapshot cutoff (UTC, exclusive): {as_of.isoformat()}",
        f"Overdue rule: {describe_overdue_rule(overdue_hours)}",
        "", "## Snapshot", "",
        f"- Valid input records: {accepted}",
        f"- Rejected input records: {len(rejected)}",
        f"- Open tickets at cutoff: {len(snapshot)}",
        f"- Overdue tickets at cutoff: {sum(item.overdue for item in snapshot)}",
               "", "## Weekly activity", "",
        "| Week of (UTC) | Opened | Resolved | Open at cutoff | Overdue | Avg. resolution hours | On time |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for week in weeks:
        label = week.week_start_utc + (" (partial)" if week.partial_week else "")
        average = week.avg_resolution_hours
        duration = "—" if average is None else f"{average:.2f}"
        on_time = "—"
        if week.on_time_pct is not None:
            on_time = f"{week.on_time_resolved} of {week.tickets_resolved} ({week.on_time_pct:.2f}%)"
        lines.append(
            f"| {label} | {week.tickets_opened} | {week.tickets_resolved} | "
            f"{week.open_at_cutoff} | {week.overdue_at_cutoff} | {duration} | {on_time} |"
        )
    lines += ["", "## Open tickets by category", ""]
    if snapshot:
        lines += ["| Category | Open at cutoff | Overdue |", "| --- | ---: | ---: |"]
        lines += [
            f"| {markdown_cell(row.category)} | {row.open_tickets} | {row.overdue_tickets} |"
            for row in backlog_by_category(snapshot)
        ]
    else:
        lines.append("No tickets were open at the cutoff.")
    lines += [
        "", "Open and overdue are snapshots, so they should not be added across weeks.",
        "See the CSV files for the ticket list, weekly cutoffs, and rejected input rows.", "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Turn a support-ticket CSV into a weekly operations report.")
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("--as-of", required=True, help="Exclusive cutoff, e.g. 2026-12-15T00:00:00Z")
    parser.add_argument(
        "--overdue-hours", type=float, default=None,
        help="Use one overdue target for every priority instead of the targets in priority_rules.py",
    )
    parser.add_argument("--weeks", type=int, default=4, help="Number of calendar weeks to display (1–52)")
    parser.add_argument("--out-dir", type=Path, default=Path("output"))
    args = parser.parse_args()
    if args.overdue_hours is not None and (
        not math.isfinite(args.overdue_hours) or args.overdue_hours <= 0
    ):
        parser.error("--overdue-hours must be a finite, positive number")
    if not 1 <= args.weeks <= 52:
        parser.error("--weeks must be between 1 and 52")

    filenames = ("weekly_metrics.csv", "open_tickets.csv", "rejected_rows.csv", "summary.md")
    outputs = [args.out_dir / name for name in filenames]
    try:
        if args.input_csv.resolve() in {path.resolve() for path in outputs}:
            raise ValueError("the input CSV cannot also be an output file")
        if not args.input_csv.exists():
            raise ValueError(f"input file not found: {args.input_csv}")
        as_of = parse_timestamp(args.as_of)
        tickets, rejected = load_tickets(args.input_csv)
        weeks = weekly_metrics(tickets, as_of, args.overdue_hours, args.weeks)
        snapshot = open_tickets_at(tickets, as_of, args.overdue_hours)

        args.out_dir.mkdir(parents=True, exist_ok=True)
        write_csv(outputs[0], WeeklyMetrics, weeks)
        write_csv(outputs[1], OpenTicket, snapshot)
        write_csv(outputs[2], RejectedRow, rejected)
        write_summary(outputs[3], as_of, args.overdue_hours, len(tickets), rejected, weeks, snapshot)
    except (OSError, ValueError, OverflowError, csv.Error) as error:
        parser.exit(2, f"Error: {error}\n")
    print(f"Finished: {len(tickets)} valid, {len(rejected)} rejected. Results: {args.out_dir}")


if __name__ == "__main__":
    main()
