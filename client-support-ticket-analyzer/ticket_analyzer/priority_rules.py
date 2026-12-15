"""Decide when an open ticket counts as overdue. Change the targets here."""

# Elapsed hours from creation until an open ticket becomes overdue.
OVERDUE_TARGET_HOURS = {"high": 24.0, "medium": 48.0, "low": 72.0}


def overdue_threshold(priority: str, override_hours: float | None = None) -> float:
    """Return the target for one ticket. An override replaces every priority's target."""
    if override_hours is not None:
        return override_hours
    return OVERDUE_TARGET_HOURS[priority]


def is_overdue(age_hours: float, threshold_hours: float) -> bool:
    """A ticket is overdue from the exact moment its age reaches the target."""
    return age_hours >= threshold_hours
