# Your feature: how often do we finish on time?

This part is yours. There is no code for it in the project.

## The question to answer

A support lead asks: **"Of the tickets we resolved each week, what share did we finish within the limit for their priority?"**

Today's report cannot answer that. It shows the average time, but an average can fool you. Three quick tickets and one very slow one can give the same average as four tickets that were all a bit late. The overdue count does not help either, because it only looks at tickets that are still open. Once a late ticket is resolved, it drops off the list.

## What it must do

- Look at tickets **resolved** in each week, using the same weeks and cutoffs as the rest of the report.
- Compare each ticket's time from created to resolved with the limit for its priority.
- Follow the same rule as the overdue check. A ticket becomes overdue at the exact moment it reaches its limit, so a ticket resolved exactly at its limit was **not** on time.
- Show the result in the weekly report and in the summary.

## What you must decide

Write down your answers before you write any code. One sentence each is enough.

1. What should a week with no resolved tickets show? Look at how the average handles it.
2. Will you show a percentage, a count such as "3 of 4", or both? Which one is less likely to mislead someone when only one ticket was resolved?
3. Will you add columns to `weekly_metrics.csv` or make a new file? What could break for someone who already uses the old file?
4. When someone uses `--overdue-hours`, should this number use that limit too? (The last table below assumes yes.)
5. Where should the code live? Can you reuse something from `priority_rules.py` so the limits are not written down twice?
6. This number leaves out tickets that are still open. How could that make a bad week look good? What will you tell the reader?

## Examples to test with

### 1. A small practice file

```powershell
py -m ticket_analyzer data/practice_resolution_targets.csv --as-of 2026-12-21T00:00:00Z --weeks 3 --out-dir output/practice
```

| Ticket | Priority | What happened | Expected |
| --- | --- | --- | --- |
| P01 | high | Resolved after 23 hours, 59 minutes, 59 seconds | On time |
| P02 | high | Resolved after exactly 24 hours | Late |
| P03 | low | Resolved after 71 hours | On time |
| P04 | low | Still open | Not counted |
| P05 | medium | Resolved after 36 hours, exactly at Monday midnight | On time, in the week of 2026-12-14 |
| P06 | high | Resolved exactly at the cutoff | Not counted until the next report |

| Week of | Resolved | On time | Share |
| --- | ---: | ---: | ---: |
| 2026-11-30 | 0 | 0 | your decision 1 |
| 2026-12-07 | 3 | 2 | 66.67% |
| 2026-12-14 | 1 | 1 | 100% |

### 2. The main sample file

Use the normal demo command from the README.

| Week of | Resolved | On time | Late tickets |
| --- | ---: | ---: | --- |
| 2026-11-23 | 1 | 1 | none |
| 2026-11-30 | 4 | 3 | T003 |
| 2026-12-07 | 3 | 1 | T007, T011 |
| 2026-12-14 | 2 | 2 | none |

T011 is a good one to check by hand. It is a medium ticket that took exactly 48 hours.

### 3. The same file with one limit

Add `--overdue-hours 24` to the demo command. The on-time counts should become 1, 1, 1, and 1.

## A good order to work in

1. Answer the six questions above.
2. Work out P01 and P02 by hand.
3. Write a test for those two tickets. Run it and watch it fail. That proves the test is really checking something.
4. Write the smallest piece of code that makes it pass.
5. Add tests for P05, P06, and the week with nothing resolved.
6. Add the result to the reports.
7. Run all the tests. `test_saved_examples_match_a_fresh_run` will fail if you changed a report. That is expected. Check the new reports yourself first, and only then update the saved examples:

```powershell
py -m ticket_analyzer data/support_tickets.csv --as-of 2026-12-15T00:00:00Z --out-dir example_output
```

8. Update the README, including the part about who made what.

## Questions to practise explaining

- Why is a ticket overdue at exactly its limit, and not one second later?
- T017 was resolved exactly at the demo cutoff. Why is it still on the open list?
- How do you know a repeated ticket ID cannot make the weekly numbers bigger?
- What goes wrong if you add up the "open" column for all four weeks?
- If a manager wanted limits in working hours, what extra information would you need?

## Before you share it as a work sample

Save the reference build as your first Git commit. Put your own feature and tests in separate commits after it. Then anyone can see exactly what you did. If a job or course asks for work you wrote entirely by yourself, this project does not meet that rule, so send something else.
