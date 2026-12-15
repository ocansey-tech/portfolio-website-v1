# Client Support Ticket Analyzer

This is a small Python tool for a support lead. You give it a CSV file of support tickets and a date. It gives you back four reports that answer three questions:

1. How many tickets came in, and how many were resolved, each week?
2. Which tickets are still open, and which of those are overdue?
3. Which rows in the CSV file are broken and need fixing?

All the sample tickets are made up. There are no real names, emails, or messages in this project.

>  Please read "How this version was made" near the end before you share it as your own work.

## Weekly on-time resolution

The report shows how many tickets were resolved before their priority deadline and what percentage of all resolved tickets that represents. A ticket resolved exactly at its deadline counts as late. Weeks with zero resolutions show a blank percentage in the CSV.

I tested the deadline boundary and verified all 33 tests on Windows.

## Set it up on Windows

You need Python 3.10 or newer. There is nothing else to install.

1. If you downloaded a ZIP file, extract it. In File Explorer, right-click it and choose **Extract All**.
2. Open the project folder that contains this README.
3. Click the address bar at the top of File Explorer, type `powershell`, and press Enter. A PowerShell window opens in the right folder.
4. Check that Python is there:

```powershell
py --version
```

If Windows says it does not know `py`, try `python` instead. On a Mac or Linux computer, use `python3`.

## Run the demo

```powershell
py -m ticket_analyzer data/support_tickets.csv --as-of 2026-12-15T00:00:00Z
```

You should see this:

```text
Finished: 18 valid, 6 rejected. Results: output
```

The tool creates a folder named `output` with the four reports. Start with `output/summary.md`. The same reports, already made for you, are in `example_output/`.

## Run the tests

```powershell
py -m unittest discover -s tests -v
```

The last lines should say `Ran 33 tests` and `OK`.

## What the demo shows

From `example_output/summary.md`:

| Week of (UTC) | Opened | Resolved | Open at cutoff | Overdue | Avg. resolution hours | On time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026-11-23 | 3 | 1 | 3 | 2 | 4.00 | 1 of 1 (100.00%) |
| 2026-11-30 | 5 | 4 | 4 | 4 | 48.50 | 3 of 4 (75.00%) |
| 2026-12-07 | 6 | 3 | 7 | 5 | 57.33 | 1 of 3 (33.33%) |
| 2026-12-14 (partial) | 2 | 2 | 7 | 6 | 25.00 | 2 of 2 (100.00%) |

|Category|Open at cutoff|Overdue|
|-|-:|-:|
|technical|4|3|
|account|2|2|
|billing|1|1|

At the demo date, 7 tickets are open and 6 of them are overdue.

## The four reports

|File|What is in it|
|-|-|
|`summary.md`|The short version to read first: totals, the weekly table, and open tickets by category|
|`weekly_metrics.csv`|One row per week|
|`open_tickets.csv`|Every open ticket, oldest first, with its age, its priority, the limit used (`threshold_hours`), and whether it is overdue|
|`rejected_rows.csv`|Every broken row, with its line number in the CSV file, the ticket ID if it is safe to show, and the reason|

If you run the tool again into the same folder, it replaces these four files.

## What the numbers mean

**Cutoff.** This is the date and time you type after `--as-of`. The report shows how things stood at that moment. Anything that happens exactly at the cutoff, or later, is left for the next report. The tool never looks at today's date, so the same command always gives the same answer.

**Week.** Weeks start on Monday at midnight in UTC, the standard world time. If the cutoff falls in the middle of a week, that week is marked "partial", because it is not finished yet.

**Opened and resolved.** A ticket is counted as opened in the week it was created, and as resolved in the week it was resolved. Those can be two different weeks.

**Average resolution hours.** For the tickets resolved in a week, this is the average time from created to resolved. If nothing was resolved that week, the CSV file leaves it blank and the summary shows a dash. It does not say zero, because zero would mean "solved instantly".

**Open at cutoff.** The ticket was created before the cutoff and was not resolved before it. Old tickets still count, even if they were created before the first week in the table.

**Overdue at cutoff.** The ticket is open and has reached the limit for its priority:

|Priority|Overdue once it is this old|
|-|-:|
|high|24 hours|
|medium|48 hours|
|low|72 hours|

A ticket becomes overdue at the exact moment it reaches its limit. These are plain clock hours, so nights, weekends, and holidays all count.

Do not add up "open" or "overdue" across weeks. The same ticket can be open in several weeks, so you would count it more than once.

Ages in `open_tickets.csv` are rounded to two decimals, but the overdue check uses the exact age. A ticket that is one second short of 24 hours shows as `24.0` and is not overdue yet.

## Other things you can change

```powershell
py -m ticket_analyzer data/support_tickets.csv --as-of 2026-12-15T00:00:00Z --overdue-hours 72 --weeks 2 --out-dir output/limit72
```

* `--overdue-hours 72` uses one limit for every ticket and ignores the limits above.
* `--weeks 2` shows the last two weeks. You can pick 1 to 52. The normal setting is 4.
* `--out-dir output/limit72` saves the reports in a different folder.

To change the normal limits for good, edit the numbers at the top of `ticket_analyzer/priority_rules.py`. The tests and `example_output/` expect 24, 48, and 72, so update those too.

## What the CSV file must look like

The first line must have these column names: `ticket_id`, `created_at`, `resolved_at`, `category`, `priority`. Extra columns are ignored.

* **ticket_id:** up to 64 letters, numbers, hyphens, or underscores. It must start with a letter or number.
* **created_at** and **resolved_at:** a date and time that also says which time zone it is in. `2026-12-14T13:00:00Z` is in UTC. `2026-12-14T14:00:00+01:00` is the same moment on a clock one hour ahead. Include the colon in `+01:00`, because Python 3.10 needs it.
* Leave **resolved_at** empty if the ticket is still open.
* **priority:** high, medium, or low.

If the same ticket ID appears more than once, the tool keeps the first good row and reports the others. If a row has several problems, the report names the first one found.

## If something goes wrong

|What you see|What to do|
|-|-|
|`input file not found`|Check the file name, and check that PowerShell is open in the folder that holds this README.|
|`missing required columns`|Check the first line of your CSV file. In some countries, Excel saves files with semicolons instead of commas. This tool needs commas.|
|`Permission denied`|One of the reports is probably open in Excel. Close it and run the command again.|
|A report opens in Excel with everything in one column|In a blank workbook, use **Data > From Text/CSV** and choose comma as the separator.|

## How the code fits together

Read the files in this order:

1. `data/support_tickets.csv` is the sample input.
2. `ticket_analyzer/data.py` checks each row. Good rows go on. Broken rows go to the rejected list with a reason.
3. `ticket_analyzer/priority_rules.py` holds the overdue limits and the overdue check. It is the shortest file.
4. `ticket_analyzer/metrics.py` builds the open-ticket list, the weekly numbers, and the category counts.
5. `ticket_analyzer/__main__.py` reads the command you typed, runs the steps above, and writes the four reports.

The tests are in five files:

* `tests/test_project.py` has the 11 tests that came with the starter. They have not been changed.
* `tests/test_validation.py` checks broken rows.
* `tests/test_priority_rules.py` checks the overdue limits, exact cutoffs, and category counts.
* `tests/test_reports.py` runs the real command and checks the finished files.
* `tests/test_on_time.py` checks the weekly on-time resolution count.

## What this tool does not do

It does not know about working hours or holidays. It does not handle tickets that were reopened or put on hold. It treats `T1` and `t1` as two different tickets.

## How this version was made



**The starter already had:** row checking, weekly numbers, the open-ticket list, one 48-hour limit for every ticket, and 11 tests.

**The reference build added:**

* separate limits for high, medium, and low priority, in their own file
* the `threshold_hours` column in `open_tickets.csv`
* open and overdue tickets by category in the summary
* a clearer message when the input file is missing
* a fix for a starter bug: one date too early or too late for Python to convert to UTC used to stop the whole report, and now only that row is rejected
* 21 more tests, new example reports, and this README

I extended the starter project with step-by-step guidance to report how many tickets were resolved on time each week and what percentage that represents.

I checked the results in the CSV and Markdown reports and ran all 33 tests successfully on Windows.3 tests successfully on Windows.
