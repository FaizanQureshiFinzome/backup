"""Load today's backup zips into the tables that are already there.

The daily counterpart to ``db_ops.py --load``.  That one walks the whole
folder -- 379 zips, 2.9 GB -- to pick up a few thousand new rows.  This one
takes today's date from ``datetime.today()``, keeps only the zips stamped
with that date, and loads those.

The intended routine: after the market closes, copy the evening zip into
each machine's folder under ``D:\\RTX backups``, then run::

    python load_today.py

Nothing new is created.  Rows go into the same four tables
(``order_books``, ``trade_books``, ``position_books``, ``signals``) through
``db_ops.load_table``, which upserts on ``(machine, row id)``.  That is what
makes a second run harmless: rows already stored are refreshed in place
rather than inserted again, so if you are not sure the load went through,
just run it again.

Which zips are "today's" is decided by the timestamp in the filename
(``db_backup_20260810_163000.zip``), not by the file's modification time --
copying a file changes its mtime, and that would make an old zip look like
today's.

Command line::

    python load_today.py                    # today, every machine
    python load_today.py 2026-08-07         # a day you missed
    python load_today.py --machine AXT      # one machine
    python load_today.py --dry-run          # say what would load, load nothing
    python load_today.py signals            # one table

``--export`` writes the day out as CSVs instead of loading it, which is the
same day's zips through ``extract_backup.export_daily``::

    python load_today.py 2026-08-07 --export          # -> daily/2026-08-07/
    python load_today.py 2026-08-07 --export outbox   # somewhere else

No database is touched on that path -- it does not even connect, so it works
when Postgres is down.  ``extract_backup.py --export`` does the same thing
for the *whole* archive; this is the one-day version.  Note the folder a row
lands in comes from its ``created_at``, not from the zip's stamp, so a
morning zip full of the previous session's late rows will write the previous
day's folder.

A note on what this does NOT do: it has no memory of what it loaded before.
Point it at a date and it reads that date's zips, every time.  That is fine
because the upsert makes repeats free, but it does mean the script cannot
tell you "you forgot Tuesday" -- run it with Tuesday's date and it will
backfill.
"""

from __future__ import annotations

import collections
import sys
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

import db_ops
import extract_backup as eb
from extract_backup import CORE_TABLES


def day_bounds(day):
    """``(start, end)`` spanning *day*, for ``list_backups``'s stamp filter."""
    start = datetime(day.year, day.month, day.day)
    return start, start + timedelta(days=1, microseconds=-1)


def backups_for(day=None, machines=None, verbose=True):
    """The zips stamped with *day*, across every machine folder.

    *day* defaults to ``datetime.today()``.  Empty zips (there are a fair
    few, from backup runs that produced nothing) are already dropped by
    ``list_backups``.
    """
    day = day or datetime.today().date()
    start, end = day_bounds(day)
    return eb.list_backups(start=start, end=end, machines=machines,
                           verbose=verbose)


def unreadable(backups):
    """``[(backup, reason)]`` for zips that will not open.

    Worth checking up front, because ``extract_backup`` catches BadZipFile
    and moves on -- so a zip caught mid-copy would otherwise be skipped in
    silence and the day would look loaded when it was not.  Only the central
    directory is read, so this is a seek even on a 40 MB file.
    """
    bad = []
    for b in backups:
        try:
            with zipfile.ZipFile(b.path) as zf:
                zf.namelist()
        except (zipfile.BadZipFile, OSError) as exc:
            bad.append((b, f'{exc.__class__.__name__}: {exc}'))
    return bad


def missing_machines(backups, machines=None):
    """Machine folders that have no zip for the day.

    The files are copied in by hand, so the likely mistake is copying three
    of the four.  Nothing else in the pipeline would mention it.
    """
    present = {b.machine for b in backups}
    return sorted(m for m in (machines or eb.machines()) if m not in present)


def check_tables(conn, tables=CORE_TABLES):
    """Fail early if a target table is not there. Nothing is created here."""
    with conn.cursor() as cur:
        absent = [t for t in tables
                  if not cur.execute('select to_regclass(%s) is not null',
                                     (t,)).fetchone()[0]]
    if absent:
        raise RuntimeError(
            f'table(s) missing: {", ".join(absent)}. This script only loads '
            f'into tables that already exist -- create them with '
            f'"python db_ops.py --create" first.')


def describe_bad(bad, backups):
    """Explain unreadable zips, and say whether the day survives without them.

    A machine's scheduled 16:30 backup sometimes lands truncated while a
    later retry the same evening is fine -- four of the five corrupt zips in
    this archive are AXT 16:30 files.  So "this zip is broken" and "this
    machine's day is lost" are different statements, and the message says
    which one applies.
    """
    ok_by_machine = collections.Counter(
        b.machine for b in backups if b not in {x for x, _ in bad})
    lines = []
    for b, why in bad:
        others = ok_by_machine[b.machine]
        cover = (f'{others} other readable zip(s) for {b.machine} that date'
                 if others else
                 f'NO other readable zip for {b.machine} that date')
        lines.append(f'  {b.machine}/{b.name}\n'
                     f'      {why}\n'
                     f'      {cover}')
    return '\n'.join(lines)


def day_backups(day=None, machines=None, dry_run=False, skip_unreadable=False,
                verb='load', verbose=True):
    """The day's zips, listed, reported on, and checked before use.

    Shared by ``load_day`` and ``export_day`` so a missing machine or a
    truncated zip reads the same either way.  If anything the checks matter
    more for the export -- a short day loaded into Postgres still shows up in
    the row counts afterwards, whereas a short day written to CSV just looks
    like a quiet session.  *verb* only picks the wording.

    Returns ``[]`` when there is nothing to do: no zips for the date, or
    *dry_run*, which reports and writes nothing.
    """
    day = day or datetime.today().date()
    backups = backups_for(day, machines=machines, verbose=verbose)
    if verbose:
        print(f'\n{day:%A %d %B %Y}: {len(backups)} zip(s) found', file=sys.stderr)
        for b in backups:
            print(f'  {b.machine:6s} {b.name}  '
                  f'{b.path.stat().st_size / 1e6:>6.1f} MB', file=sys.stderr)
        for m in missing_machines(backups, machines):
            print(f'  {m:6s} -- no zip for this date', file=sys.stderr)

    # Checked before anything is written, so a broken file never leaves the
    # day half-done.  A dry run reports instead of raising -- a preview that
    # cannot preview a bad day is no use for diagnosing one.
    bad = unreadable(backups)
    if bad:
        report = describe_bad(bad, backups)
        if dry_run or skip_unreadable:
            print(f'\n{len(bad)} unreadable zip(s):\n{report}', file=sys.stderr)
            if skip_unreadable:
                print(f'  --skip-unreadable given: {verb}ing the rest',
                      file=sys.stderr)
            skip = {b.path for b, _ in bad}
            backups = [b for b in backups if b.path not in skip]
        else:
            raise RuntimeError(
                f'{len(bad)} zip(s) will not open:\n{report}\n'
                f'Nothing was {verb}ed. If you have just copied them in, wait '
                f'for the copy to finish and run again. If a file is broken '
                f'in the archive, re-run with --skip-unreadable to {verb} the '
                f'rest of the day.')

    if not backups:
        if verbose:
            print(f'nothing to {verb}', file=sys.stderr)
        return []
    if dry_run:
        if verbose:
            print(f'dry run -- {len(backups)} zip(s) would {verb}, '
                  f'nothing written', file=sys.stderr)
        return []
    return backups


def load_day(conn, day=None, tables=CORE_TABLES, machines=None,
             fix_dates=True, dry_run=False, skip_unreadable=False,
             verbose=True):
    """Load *day*'s zips into the existing tables. Returns summary dicts."""
    day = day or datetime.today().date()
    check_tables(conn, tables)

    backups = day_backups(day, machines=machines, dry_run=dry_run,
                          skip_unreadable=skip_unreadable, verbose=verbose)
    if not backups:
        return []

    # One table at a time, so only one frame is resident at once.
    return [db_ops.load_table(conn, t, backups=backups, fix_dates=fix_dates,
                              verbose=verbose)
            for t in tables]


def export_day(day=None, out_dir='daily', tables=CORE_TABLES, machines=None,
               fix_dates=True, dry_run=False, skip_unreadable=False,
               verbose=True):
    """Write *day*'s zips out as per-day CSVs.  No database involved.

    The CSV counterpart to ``load_day`` -- same zips, same up-front checks,
    but the rows land in ``<out_dir>/<YYYY-MM-DD>/<table>.csv`` through
    ``extract_backup.export_daily``.  Nothing here connects to Postgres, so
    this still works with the database down.

    The day in the folder name is each row's ``created_at``, not the zip's
    stamp, so one date's zips can write more than one folder -- see
    ``export_daily``.  Returns its manifest DataFrame (empty if no zips).
    """
    day = day or datetime.today().date()
    backups = day_backups(day, machines=machines, dry_run=dry_run,
                          skip_unreadable=skip_unreadable, verb='export',
                          verbose=verbose)
    if not backups:
        return pd.DataFrame()

    return eb.export_daily(out_dir, tables=tables, backups=backups,
                           fix_dates=fix_dates, verbose=verbose)


if __name__ == '__main__':
    argv = sys.argv[1:]

    def take(flag, default=None):
        if flag in argv:
            i = argv.index(flag)
            argv.pop(i)
            return argv.pop(i)
        return default

    def take_folder(flag, default):
        """Pop *flag*, and the folder after it only if that is what follows.

        ``--export`` takes an optional folder, so the token after it is just
        as likely to be the date, a table name, another flag, or nothing at
        all -- none of which should be swallowed as the output folder.
        """
        if flag not in argv:
            return default
        i = argv.index(flag)
        argv.pop(i)
        if i < len(argv) and not argv[i].startswith('--') \
                and argv[i] not in CORE_TABLES:
            try:
                datetime.strptime(argv[i], '%Y-%m-%d')
            except ValueError:
                return argv.pop(i)
        return default

    machine = take('--machine')
    export = '--export' in argv
    out_dir = take_folder('--export', 'daily')
    dry_run = '--dry-run' in argv
    raw_dates = '--raw-dates' in argv
    skip_unreadable = '--skip-unreadable' in argv
    argv = [a for a in argv if not a.startswith('--')]

    # A bare date argument overrides today; anything else is a table name.
    day, wanted = None, []
    for arg in argv:
        if arg in CORE_TABLES:
            wanted.append(arg)
            continue
        try:
            day = datetime.strptime(arg, '%Y-%m-%d').date()
        except ValueError:
            sys.exit(f'not a date or a known table: {arg!r}\n'
                     f'dates look like 2026-08-10; tables are '
                     f'{", ".join(CORE_TABLES)}')
    wanted = wanted or list(CORE_TABLES)
    day = day or datetime.today().date()

    # The export path never connects, so it still runs with Postgres down.
    if export:
        try:
            manifest = export_day(day, out_dir, wanted,
                                  machines=[machine] if machine else None,
                                  fix_dates=not raw_dates, dry_run=dry_run,
                                  skip_unreadable=skip_unreadable)
        except RuntimeError as exc:
            sys.exit(f'\n{exc}')
        if not manifest.empty:
            print(f'\n{manifest.to_string(index=False)}')
            print(f'\n{manifest["rows"].sum():,} rows in '
                  f'{manifest["date"].nunique()} date folder(s) -> '
                  f'{Path(out_dir).resolve()}')
        sys.exit(0)

    with db_ops.connect() as conn:
        print(f'connected to {db_ops.dsn()["dbname"]} at '
              f'{db_ops.dsn()["host"]}:{db_ops.dsn()["port"]}')
        try:
            results = load_day(conn, day, wanted,
                               machines=[machine] if machine else None,
                               fix_dates=not raw_dates, dry_run=dry_run,
                               skip_unreadable=skip_unreadable)
        except RuntimeError as exc:
            # These are the expected operator-facing problems -- an
            # unreadable zip, a missing table.  A traceback would bury the
            # one line that says what to do about it.
            sys.exit(f'\n{exc}')
        if results:
            rows = sum(r['rows'] for r in results)
            new = sum(r['inserted'] for r in results)
            upd = sum(r['updated'] for r in results)
            print(f'\n{day:%Y-%m-%d}: {rows:,} rows read -> {new:,} new, '
                  f'{upd:,} refreshed in '
                  f'{sum(r["seconds"] for r in results):.0f}s')

            print('\ndatabase now holds:')
            db_ops._print_status(conn, by_machine=True)
