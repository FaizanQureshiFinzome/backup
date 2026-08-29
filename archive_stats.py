"""Inventory an archive or folder: how many files of each kind, over what dates.

Answers "what is actually in here?" for the backup archives -- for every
family of similarly-named files, the count, the first and last date, and how
much space they take.  Zips are opened and their contents counted too, so a
zip-of-zips is reported level by level.

Three naming shapes turn up in these archives, and all three are recognised::

    order_books_20260807_163001.csv        family + date + time
    db_backup_20260807_165335.zip          family + date + time
    Test01082026_20260801.json             family + ddmmyyyy + date
    nseFOOMSRT01TEST22092025_20250922.json  (same shape, digits in the family)

The trailing ``_YYYYMMDD`` is the date that gets used -- it is the one that
is unambiguous.  Anything unrecognised is still counted, just without a date.

Command line::

    python archive_stats.py "D:\\RT01\\transaction_charges_20260807_163001.csv.zip"
    python archive_stats.py "D:\\RTX backups"          # a folder works too
    python archive_stats.py <path> --excel             # .xlsx, one sheet per level
    python archive_stats.py <path> --excel report.xlsx # ...under your own name
    python archive_stats.py <path> --flat              # do not open nested zips
    python archive_stats.py <path> --csv stats.csv     # save the table as csv

From Python::

    import archive_stats
    entries = archive_stats.scan(path)          # one row per file
    archive_stats.summarise(entries)            # the per-family table
"""

from __future__ import annotations

import io
import re
import sys
import textwrap
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd

# <family>_<YYYYMMDD>_<HHMMSS>.<ext>
STAMPED = re.compile(r'^(?P<family>.+?)_(?P<date>\d{8})_(?P<time>\d{6})$')
# <family>_<YYYYMMDD>.<ext>  -- the family may itself end in a ddmmyyyy run
DATED = re.compile(r'^(?P<family>.+?)_(?P<date>\d{8})$')
# a ddmmyyyy glued onto the end of a family name, as in Test01082026
TRAILING_DATE = re.compile(r'\d{8}$')

ZIP_SUFFIX = '.zip'
MAX_EXT_LEN = 5          # ".json" is the longest extension in play


def split_extension(filename):
    """``'x_20260807_163001.csv.zip'`` -> ``('x_20260807_163001', 'csv.zip')``.

    Strips repeated short alphanumeric suffixes, so double extensions are
    reported whole rather than as just the last one.
    """
    stem, parts = filename, []
    while True:
        head, dot, ext = stem.rpartition('.')
        if not dot or not ext.isalnum() or len(ext) > MAX_EXT_LEN:
            break
        parts.append(ext.lower())
        stem = head
    return stem, '.'.join(reversed(parts))


def parse_name(filename):
    """``(family, ext, stamp)`` for one file name; *stamp* is None if undated."""
    stem, ext = split_extension(filename)

    m = STAMPED.match(stem)
    if m:
        try:
            stamp = datetime.strptime(m['date'] + m['time'], '%Y%m%d%H%M%S')
        except ValueError:
            stamp = None
        return m['family'], ext, stamp

    m = DATED.match(stem)
    if m:
        try:
            stamp = datetime.strptime(m['date'], '%Y%m%d')
        except ValueError:
            return stem, ext, None
        # 'Test01082026' -> 'Test', 'nseFOOMSRT01DR06112025' -> 'nseFOOMSRT01DR'
        family = TRAILING_DATE.sub('', m['family']) or m['family']
        return family, ext, stamp

    return stem, ext, None


def _entry(depth, container, name, size, compressed=None):
    family, ext, stamp = parse_name(name.split('/')[-1])
    return {
        'depth': depth,
        'container': container,
        'name': name,
        'family': family,
        'ext': ext,
        'stamp': stamp,
        'bytes': size,
        'compressed': size if compressed is None else compressed,
    }


def _scan_zip(data, label, depth, recurse, max_depth, rows, verbose, problems):
    """Read one zip's directory; recurse into any zips it holds."""
    try:
        zf = zipfile.ZipFile(data)
    except (zipfile.BadZipFile, OSError) as exc:
        problems.append({'archive': label, 'depth': depth,
                         'problem': exc.__class__.__name__, 'detail': str(exc)})
        if verbose:
            print(f'  skipped, cannot open: {label} ({exc})', file=sys.stderr)
        return

    with zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rows.append(_entry(depth, label, info.filename,
                               info.file_size, info.compress_size))
            nested = info.filename.lower().endswith(ZIP_SUFFIX)
            if not (recurse and nested and depth < max_depth):
                continue
            try:
                blob = zf.read(info.filename)
            except (zipfile.BadZipFile, OSError, RuntimeError) as exc:
                problems.append({'archive': f'{label} > {info.filename}',
                                 'depth': depth + 1,
                                 'problem': exc.__class__.__name__,
                                 'detail': str(exc)})
                if verbose:
                    print(f'  skipped, cannot read: {info.filename} '
                          f'({exc.__class__.__name__})', file=sys.stderr)
                continue
            if not blob:
                continue
            # One nested zip in memory at a time; the biggest here is ~60 MB.
            _scan_zip(io.BytesIO(blob), info.filename, depth + 1,
                      recurse, max_depth, rows, verbose, problems)


def scan(path, recurse=True, max_depth=3, verbose=True, problems=None):
    """One row per file found under *path*.

    *path* may be a zip, or a folder (walked recursively).  Zips are opened
    unless *recurse* is off; ``depth`` records how many zips deep a file sits,
    and ``container`` which archive or folder it came from.

    Damaged zips are skipped rather than fatal.  Pass a list as *problems*
    to collect what was skipped and why.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'no such file or folder: {path}')
    rows = []
    problems = [] if problems is None else problems

    if path.is_dir():
        for child in sorted(path.rglob('*')):
            if child.is_dir():
                continue
            rows.append(_entry(0, str(child.parent), child.name,
                               child.stat().st_size))
            if recurse and child.suffix.lower() == ZIP_SUFFIX:
                _scan_zip(child, child.name, 1, recurse, max_depth, rows,
                          verbose, problems)
    elif path.suffix.lower() == ZIP_SUFFIX:
        _scan_zip(path, path.name, 1, recurse, max_depth, rows, verbose, problems)
    else:
        rows.append(_entry(0, str(path.parent), path.name, path.stat().st_size))

    df = pd.DataFrame(rows)
    if not df.empty:
        df['date'] = pd.to_datetime(df['stamp']).dt.date
    return df


def summarise(entries, by=('depth', 'family', 'ext')):
    """Per-family counts and date span: the table this module exists for."""
    if entries.empty:
        return entries

    g = entries.groupby(list(by), dropna=False)
    out = g.agg(files=('name', 'size'),
                dated=('stamp', 'count'),
                first=('stamp', 'min'),
                last=('stamp', 'max'),
                mb=('bytes', lambda s: round(s.sum() / 1e6, 1))).reset_index()

    out['first'] = pd.to_datetime(out['first']).dt.date
    out['last'] = pd.to_datetime(out['last']).dt.date
    span = pd.to_datetime(out['last']) - pd.to_datetime(out['first'])
    out['days'] = (span.dt.days + 1).astype('Int64')   # undated families -> <NA>
    # Flag families where some files carry no parseable date.
    out['undated'] = out['files'] - out['dated']
    out = out.drop(columns='dated')
    # Outer grouping keys ascending, then biggest families first within each.
    outer = [c for c in by if c not in ('family', 'ext')]
    return (out.sort_values(outer + ['mb'], ascending=[True] * len(outer) + [False])
            .reset_index(drop=True))


def to_excel(summary, out_path, source=None, entries=None, problems=None):
    """Write the summary to .xlsx, one sheet per level, formatted to share.

    Level 1 lands on the first sheet, level 2 on the second, and so on; an
    Overview sheet at the end records what was scanned.
    """
    out_path = Path(out_path)
    sheet_cols = ['family', 'ext', 'files', 'first', 'last', 'mb', 'days', 'undated']
    widths = {'family': 32, 'ext': 9, 'files': 9, 'first': 12, 'last': 12,
              'mb': 11, 'days': 8, 'undated': 9}

    with pd.ExcelWriter(out_path, engine='xlsxwriter',
                        datetime_format='yyyy-mm-dd') as writer:
        book = writer.book
        head = book.add_format({'bold': True, 'bg_color': '#DDEBF7',
                                'border': 1, 'align': 'center'})
        fmt = {
            'files': book.add_format({'num_format': '#,##0'}),
            'undated': book.add_format({'num_format': '#,##0'}),
            'days': book.add_format({'num_format': '#,##0'}),
            'mb': book.add_format({'num_format': '#,##0.0'}),
            'first': book.add_format({'num_format': 'yyyy-mm-dd'}),
            'last': book.add_format({'num_format': 'yyyy-mm-dd'}),
        }

        for depth, part in summary.groupby('depth'):
            table = part[[c for c in sheet_cols if c in part.columns]].copy()
            # Real dates rather than date objects, so Excel can sort and
            # filter them; NaT stays blank.
            for col in ('first', 'last'):
                if col in table:
                    table[col] = pd.to_datetime(table[col])

            name = f'Level {depth}'
            table.to_excel(writer, sheet_name=name, index=False, startrow=1,
                           header=False)
            sheet = writer.sheets[name]
            for i, col in enumerate(table.columns):
                sheet.write(0, i, col, head)
                sheet.set_column(i, i, widths.get(col, 14), fmt.get(col))
            sheet.freeze_panes(1, 0)
            sheet.autofilter(0, 0, len(table), len(table.columns) - 1)

        if problems:
            pf = pd.DataFrame(problems)[['archive', 'depth', 'problem', 'detail']]
            pf.to_excel(writer, sheet_name='Skipped', index=False, startrow=1,
                        header=False)
            sheet = writer.sheets['Skipped']
            for i, col in enumerate(pf.columns):
                sheet.write(0, i, col, head)
            sheet.set_column(0, 0, 46)
            sheet.set_column(1, 1, 8)
            sheet.set_column(2, 2, 16)
            sheet.set_column(3, 3, 46)
            sheet.freeze_panes(1, 0)

        overview = [('Source', str(source) if source else ''),
                    ('Levels', int(summary['depth'].nunique())),
                    ('Files total', int(summary['files'].sum())),
                    ('MB total', round(float(summary['mb'].sum()), 1)),
                    ('Damaged zips skipped', len(problems or []))]
        if entries is not None and not entries.empty:
            dated = entries['stamp'].dropna()
            if not dated.empty:
                overview += [('Earliest file', dated.min().date()),
                             ('Latest file', dated.max().date())]
        for depth, part in summary.groupby('depth'):
            overview.append((f'Level {depth} files', int(part['files'].sum())))

        ov = pd.DataFrame(overview, columns=['item', 'value'])
        ov.to_excel(writer, sheet_name='Overview', index=False, startrow=1,
                    header=False)
        sheet = writer.sheets['Overview']
        for i, col in enumerate(ov.columns):
            sheet.write(0, i, col, head)
        sheet.set_column(0, 0, 20)
        sheet.set_column(1, 1, 70)

    return out_path


def report(path, recurse=True, max_depth=3, csv=None, excel=None):
    """Print the inventory for *path*. Returns the summary frame."""
    problems = []
    entries = scan(path, recurse=recurse, max_depth=max_depth, problems=problems)
    if entries.empty:
        print(f'nothing found in {path}')
        return entries

    total_mb = entries['bytes'].sum() / 1e6
    print(f'\n{path}')
    print(f'{len(entries):,} files, {total_mb:,.0f} MB uncompressed, '
          f'{entries["depth"].max()} level(s) deep')
    if problems:
        print(f'{len(problems)} damaged zip(s) skipped - see the end of this '
              f'report; the counts below exclude them')

    summary = summarise(entries)
    for depth, part in summary.groupby('depth'):
        n = int(part['files'].sum())
        where = {0: 'on disk', 1: 'directly inside the archive'}.get(
            depth, f'inside nested zips, {depth} levels down')
        print(f'\n--- level {depth}: {n:,} files {where}')
        with pd.option_context('display.width', 200, 'display.max_rows', 200):
            print(part.drop(columns='depth').to_string(index=False))

    if problems:
        print(f'\n--- {len(problems)} zip(s) skipped as damaged')
        for p in problems:
            print(f'    {p["archive"]}  ({p["detail"]})')
        print('    These are incomplete backups: the index at the end of the '
              'file\n    disagrees with what was actually written. Anything '
              'they hold is\n    not counted above.')

    if not csv and not excel:
        print('\n(printed to screen only - add --excel to save a shareable '
              '.xlsx, or --csv for a flat file)')

    # Windows filenames are case-insensitive, so scanning both a folder and a
    # like-named zip auto-names onto the same file. Say so rather than
    # silently replacing someone's report.
    def replaced(target):
        return '  (replaced an existing file)' if Path(target).exists() else ''

    if csv:
        note = replaced(csv)
        summary.to_csv(csv, index=False)
        print(f'\nsummary written to {Path(csv).resolve()}{note}')
    if excel:
        note = replaced(excel)
        written = to_excel(summary, excel, source=path, entries=entries,
                           problems=problems)
        names = [f'Level {d}' for d in sorted(summary['depth'].unique())]
        if problems:
            names.append('Skipped')
        names.append('Overview')
        print(f'\nexcel written to {written.resolve()}  '
              f'({", ".join(names)}){note}')
    return summary


if __name__ == '__main__':
    argv = sys.argv[1:]
    flat = '--flat' in argv
    argv = [a for a in argv if a != '--flat']

    def take_value(flag):
        """Value after *flag*, or True if the flag was given bare."""
        if flag not in argv:
            return None
        i = argv.index(flag)
        argv.pop(i)
        if i < len(argv) and not argv[i].startswith('-'):
            return argv.pop(i)
        return True

    out_csv = take_value('--csv')
    out_xlsx = take_value('--excel')

    if not argv:
        usage = __doc__.split('Command line::')[1].split('From Python')[0]
        print('No path given, so there is nothing to scan and no stats below.\n'
              'Pass the archive or folder you want counted:\n')
        print(textwrap.dedent(usage).strip())
        print('\nQuote any path containing spaces.')
        sys.exit(1)

    for target in argv:
        # A bare --excel / --csv names the output after what was scanned.
        stem = Path(target.rstrip('\\/')).name.split('.')[0] or 'archive'
        stem = re.sub(r'\s+', '_', stem.strip())      # easier to pass around
        xlsx = f'{stem}_stats.xlsx' if out_xlsx is True else out_xlsx
        csv = f'{stem}_stats.csv' if out_csv is True else out_csv
        try:
            report(target, recurse=not flat, csv=csv, excel=xlsx)
        except FileNotFoundError as exc:
            # Several targets plus a miss usually means one path with spaces
            # got split by the shell into pieces.
            hint = ('\nIf that was meant to be one path, quote it: '
                    f'"{" ".join(argv)}"' if len(argv) > 1 else '')
            sys.exit(f'{exc}{hint}')
