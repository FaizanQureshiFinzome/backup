"""Read the RTX zipped DB backups into pandas DataFrames.

Layout of the backup folder -- one subfolder per trading machine::

    D:\\RTX backups\\RT01\\db_backup_20260807_165335.zip
        instruments.csv                          <- no stamp, same dump every time
        order_books_20260807_165335.csv
        trade_books_20260807_165335.csv
        position_books_20260807_165335.csv
        signals_20260807_165335.csv
        ... (one CSV per table, stamped with the zip's timestamp)
    D:\\RTX backups\\AXT\\db_backup_20260807_165552.zip
    D:\\RTX backups\\ST01\\...

The subfolder name is the machine, and it is carried through onto every row
as the ``machine`` column.  New machines need no code change -- any
subfolder holding ``db_backup_*.zip`` files is picked up automatically.

Each machine runs its OWN database with its OWN sequences, so row ids are
only unique *within* a machine.  RT01 and AXT share 163,129 of their sid
values, all belonging to completely different signals.  Everything that
identifies a row is therefore keyed on ``(machine, id)``, never the id
alone -- dedupe here, primary key in db_schema.

Each zip is a full snapshot of that machine's DB at that moment, and the DB
is cleared every trading day, so a day's evening snapshot is a superset of
that day's morning one (and identical to the next morning's).  Row ids are
never reused across days within a machine, so the whole history is recovered
by concatenating every snapshot and keeping, for each ``(machine, id)``, the
row from the newest snapshot that contains it -- that is what ``load_table``
does by default.  Pass ``dedupe=False`` to keep every snapshot's copy of a
row instead (useful for watching a row change over the day).

Typical use::

    import extract_backup as eb

    orders  = eb.load_table('order_books')            # every machine
    trades  = eb.load_table('trade_books')
    pos     = eb.load_table('position_books')
    signals = eb.load_table('signals')

    eb.machines()                                     # ['AXT', 'RT01', 'ST01']
    eb.load_table('signals', backups=eb.list_backups(machines=['AXT']))

One wart to know about: some brokers write the exchange-supplied
timestamps (``exchange_timestamp``, ``order_timestamp``, ``timestamp``) as
%Y-%d-%m, so a 7 Aug trade is stored as ``2026-07-08``.  It is not uniform
-- it varies by client and by day -- so ``load_table`` leaves it as found;
call ``fix_transposed_dates`` to repair the rows that are provably swapped.
``export_daily`` does that for you.  ``created_at`` / ``updated_at`` come
from the DB and are always correct.

Run ``python extract_backup.py`` for an inventory of the folder, or
``python extract_backup.py order_books trade_books`` to load and describe
specific tables.
"""

from __future__ import annotations

import collections
import hashlib
import io
import re
import sys
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

backup_folder = r'D:\RTX backups'

ZIP_RE = re.compile(r'^db_backup_(\d{8}_\d{6})\.zip$', re.IGNORECASE)
ROOT_MACHINE = '_root'   # zips sitting directly in the backup folder
CSV_RE = re.compile(r'^(?P<table>.+)_(?P<stamp>\d{8}_\d{6})\.csv$', re.IGNORECASE)
STAMP_FMT = '%Y%m%d_%H%M%S'

TZ = 'Asia/Kolkata'

# Row id per table -- verified unique across the whole folder, so they are
# safe to dedupe on.  Tables missing here are concatenated without deduping.
PRIMARY_KEYS = {
    'audit_logs': 'id',
    'broker_creds': 'bcid',
    'combined_summery': 'id',
    'funds': 'fid',
    'machine_details': 'mid',
    'mirroring_profiles': 'mpid',
    'order_books': 'obid',
    'order_mgr_checks': 'id',
    'position_books': 'pbid',
    'position_event_packets': 'id',
    'resource_monitor': 'rid',
    'signals': 'sid',
    'staging_position_event_packets': 'id',
    'state_counter': 'id',
    'summery_snapshots': 'id',
    'symbol_details': 'eid',
    'sys_position_books': 'pbid',
    'system_properties': 'property',
    'trade_books': 'tbid',
    'transaction_charges': 'tcid',
}

# The four tables that carry the trading history.
CORE_TABLES = ('order_books', 'trade_books', 'position_books', 'signals')

# Columns holding a timestamp.  Anything that parses as a plain number is
# left alone (signals.execution_time is a duration in seconds, not a time).
_DATETIME_COLS = re.compile(
    r'(^|_)(created_at|updated_at|last_updated|timestamp|time|date|expiry|'
    r'ts|at|seen_at|sent_at|received_at|expected_at)$'
)

# Identifiers and codes: keep them as text so long ids do not turn into
# floats and leading zeros survive.
_ID_COLS = re.compile(r'(id|ids|token|number|pan|pin|totp|secret|code)$')

# Exchange-supplied timestamps.  Some broker adapters write these as
# %Y-%d-%m, so a trade on 7 Aug is stored as '2026-07-08' -- see
# fix_transposed_dates().  created_at/updated_at come from the DB and are
# always right.
EXCHANGE_TIME_COLS = ('exchange_timestamp', 'timestamp', 'order_timestamp',
                      'exchange_time', 'received_time')


@dataclass(frozen=True)
class Backup:
    """One ``db_backup_*.zip`` file, and the machine it belongs to."""

    path: Path
    stamp: datetime
    machine: str

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def date(self):
        return self.stamp.date()

    def __repr__(self) -> str:  # keeps lists of backups readable
        return f'<Backup {self.machine} {self.stamp:%Y-%m-%d %H:%M:%S}>'


def _md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def dedupe_across_machines(backups, verbose=True):
    """Drop zips that are a byte-for-byte copy of another machine's backup.

    A backup folder sometimes gets seeded with a copy of another machine's
    zips -- CTX carries 49 of AXT's, for instance.  Loading those as CTX
    data would file one machine's rows under another's name and duplicate
    them.  A given set of bytes belongs to exactly one machine, so each
    duplicate group is attributed to a single owner and the copies dropped.

    The owner is the machine whose *own* (non-duplicated) backups already
    span that timestamp -- the machine demonstrably running at the time.
    If that is ambiguous the first machine alphabetically wins, so the
    result never depends on directory order.

    Hashing is limited to zips that collide on both name and size, so the
    usual case costs nothing.
    """
    by_sig = collections.defaultdict(list)
    for b in backups:
        by_sig[(b.name, b.path.stat().st_size)].append(b)
    suspects = [g for g in by_sig.values() if len({b.machine for b in g}) > 1]
    if not suspects:
        return backups

    by_hash = collections.defaultdict(list)
    for group in suspects:
        for b in group:
            by_hash[_md5(b.path)].append(b)
    shared = [g for g in by_hash.values() if len({b.machine for b in g}) > 1]
    if not shared:
        return backups

    copies = {b.path for g in shared for b in g}
    # Date span of each machine's unmistakably-own backups.
    span = {}
    for b in backups:
        if b.path in copies:
            continue
        lo, hi = span.get(b.machine, (b.stamp, b.stamp))
        span[b.machine] = (min(lo, b.stamp), max(hi, b.stamp))

    drop, credited = set(), collections.Counter()
    for group in shared:
        present = {b.machine for b in group}
        stamp = min(b.stamp for b in group)
        owners = [m for m in sorted(present)
                  if m in span and span[m][0] <= stamp <= span[m][1]]
        owner = owners[0] if len(owners) == 1 else sorted(present)[0]
        for b in group:
            if b.machine != owner:
                drop.add(b.path)
                credited[(b.machine, owner)] += 1

    if verbose and drop:
        detail = '; '.join(f'{n} from {m} (owned by {o})'
                           for (m, o), n in sorted(credited.items()))
        print(f'  skipping {len(drop)} duplicated zip(s): {detail}', file=sys.stderr)
    return [b for b in backups if b.path not in drop]


def machines(folder=backup_folder):
    """Machine names found under *folder* -- one per subfolder holding zips."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f'backup folder not found: {folder}')
    found = sorted(p.name for p in folder.iterdir()
                   if p.is_dir() and any(ZIP_RE.match(f.name) for f in p.iterdir()))
    if any(ZIP_RE.match(p.name) for p in folder.iterdir()):
        found.append(ROOT_MACHINE)
    return found


def list_backups(folder=backup_folder, start=None, end=None, machines=None,
                 include_empty=False, dedupe_machines=True, verbose=True):
    """Every backup zip under *folder*, oldest first, across all machines.

    Zips live in one subfolder per machine; that subfolder name becomes
    ``Backup.machine``.  Loose zips directly in *folder* are still picked up
    and tagged ``_root``, so an older flat layout keeps working.

    *start* / *end* accept anything ``pd.Timestamp`` understands (``'2026-07-01'``)
    and filter on the snapshot time, inclusive.  *machines* restricts to the
    named machines.  Empty zips -- there are a fair few, from backup runs
    that produced nothing -- are dropped unless *include_empty* is set.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f'backup folder not found: {folder}')

    def scan(directory, machine):
        for path in directory.iterdir():
            m = ZIP_RE.match(path.name)
            if not m:
                continue
            stamp = datetime.strptime(m.group(1), STAMP_FMT)
            if start is not None and stamp < pd.Timestamp(start):
                continue
            if end is not None and stamp > pd.Timestamp(end):
                continue
            if not include_empty and path.stat().st_size < 100:  # empty zip == 22 bytes
                continue
            found.append(Backup(path, stamp, machine))

    found = []
    scan(folder, ROOT_MACHINE)
    subfolders = sorted(p for p in folder.iterdir() if p.is_dir())
    for sub in subfolders:
        scan(sub, sub.name)

    # Before the machine filter, so asking for one machine still knows which
    # of its zips are really another machine's.
    if dedupe_machines:
        found = dedupe_across_machines(found, verbose=verbose)

    if machines:
        wanted = set(machines)
        # Check against the folders on disk, not against what survived the
        # date filter, so "--since 2027 --machine AXT" reads as empty rather
        # than as an unknown machine.
        present = {p.name for p in subfolders} | {ROOT_MACHINE}
        missing = wanted - present
        if missing:
            raise ValueError(
                f'no such machine(s): {", ".join(sorted(missing))}; '
                f'available: {", ".join(sorted(present - {ROOT_MACHINE}))}')
        found = [b for b in found if b.machine in wanted]

    return sorted(found, key=lambda b: (b.stamp, b.machine))


def list_tables(backups=None, by_machine=False):
    """Inventory of the folder: one row per table, ordered by size on disk.

    With *by_machine*, one row per machine per table instead -- handy for
    seeing which machines actually carry which tables.
    """
    backups = list_backups() if backups is None else backups

    rows = {}
    for bk in backups:
        try:
            with zipfile.ZipFile(bk.path) as zf:
                infos = zf.infolist()
        except zipfile.BadZipFile:
            continue
        for info in infos:
            m = CSV_RE.match(info.filename)
            table = m.group('table') if m else Path(info.filename).stem
            gkey = (bk.machine, table) if by_machine else table
            row = rows.setdefault(gkey, {'machine': bk.machine, 'table': table,
                                         'files': 0, 'bytes': 0,
                                         'first': bk.stamp, 'last': bk.stamp})
            row['files'] += 1
            row['bytes'] += info.file_size
            row['first'] = min(row['first'], bk.stamp)
            row['last'] = max(row['last'], bk.stamp)

    out = pd.DataFrame(rows.values())
    if out.empty:
        return out
    out['mb'] = (out['bytes'] / 1e6).round(1)
    out['key'] = out['table'].map(PRIMARY_KEYS)
    cols = (['machine', 'table', 'key', 'files', 'mb', 'first', 'last'] if by_machine
            else ['table', 'key', 'files', 'mb', 'first', 'last'])
    sort = ['machine', 'mb'] if by_machine else ['mb']
    return (out[cols].sort_values(sort, ascending=[True, False] if by_machine else False)
            .reset_index(drop=True))


def _read_csv(zf, member, **kwargs):
    """Read one member as text, everything as string (types come later)."""
    data = zf.read(member)
    if not data.strip():
        return None
    return pd.read_csv(
        io.BytesIO(data),
        dtype=str,
        keep_default_na=True,
        na_values=[''],
        low_memory=False,
        **kwargs,
    )


def _to_datetime(values):
    """Parse a string column to tz-aware Asia/Kolkata, or return None.

    Most timestamps already carry ``+05:30``.  The ones that do not (dates
    such as ``expiry``, and ``instruments.download_date``) are local times
    too, so they are localised rather than read as UTC.
    """
    try:
        parsed = pd.to_datetime(values, errors='coerce', format='mixed')
    except (ValueError, TypeError):
        parsed = None

    if parsed is None or parsed.dtype.kind != 'M':  # mixed offsets -> object
        parsed = pd.to_datetime(values, errors='coerce', format='mixed', utc=True)
        if parsed.dtype.kind != 'M':
            return None

    if parsed.dt.tz is None:
        return parsed.dt.tz_localize(TZ)
    return parsed.dt.tz_convert(TZ)


def coerce_types(df):
    """Turn the all-string frame into real dtypes, in place-ish.

    Timestamp columns become tz-aware (Asia/Kolkata); anything else that is
    fully numeric becomes numeric; id-like columns stay text.
    """
    for col in df.columns:
        # 'machine' is a label, never a value -- a machine called '01' must
        # not become an integer.
        if col in ('backup_file', 'machine') or df[col].dtype.kind not in 'OU':
            continue
        values = df[col].dropna()
        if values.empty:
            continue

        looks_numeric = pd.to_numeric(values, errors='coerce').notna().all()

        if _DATETIME_COLS.search(col) and not looks_numeric:
            parsed = _to_datetime(df[col])
            if parsed is not None and parsed.notna().sum() >= values.shape[0] * 0.99:
                df[col] = parsed
            continue

        if looks_numeric and not _ID_COLS.search(col):
            df[col] = pd.to_numeric(df[col])

    return df


def fix_transposed_dates(df, cols=None, reference='created_at'):
    """Repair exchange timestamps whose day and month are swapped.

    Some brokers write ``exchange_timestamp`` / ``order_timestamp`` as
    ``%Y-%d-%m``, so a trade booked on 7 Aug 2026 lands as ``2026-07-08``.
    It is per-broker and per-day, not uniform, so it is only repaired where
    swapping day and month makes the value agree with *reference* (the DB's
    own ``created_at``, which is always correct).  Everything else is left
    untouched.  Returns a new frame.
    """
    if reference not in df.columns:
        raise KeyError(f'{reference!r} not in frame; cannot verify a swap')

    cols = EXCHANGE_TIME_COLS if cols is None else cols
    ref = df[reference]
    out = df.copy()

    for col in (c for c in cols if c in df.columns):
        s = out[col]
        if s.dtype.kind != 'M':
            continue
        # Only rows that disagree with the reference and whose day could
        # plausibly be a month are candidates.
        candidates = s.notna() & ref.notna() & (s.dt.date != ref.dt.date) & (s.dt.day <= 12)
        if not candidates.any():
            continue

        naive = s[candidates].dt.tz_localize(None)
        swapped = pd.to_datetime({
            'year': naive.dt.year, 'month': naive.dt.day, 'day': naive.dt.month,
            'hour': naive.dt.hour, 'minute': naive.dt.minute,
            'second': naive.dt.second,
        }, errors='coerce')
        swapped += pd.to_timedelta(naive.dt.microsecond, unit='us')
        swapped = swapped.dt.tz_localize(s.dt.tz)

        agrees = swapped.dt.date == ref[candidates].dt.date
        if agrees.any():
            out.loc[swapped.index[agrees], col] = swapped[agrees]

    return out


def load_table(table, backups=None, dedupe=True, coerce=True, usecols=None,
               verbose=True):
    """Concatenate *table* across every backup into one DataFrame.

    dedupe   keep one row per id, taken from the newest snapshot holding it
             (False keeps every snapshot's copy -- see ``backup_stamp``)
    coerce   convert timestamp/numeric columns instead of leaving strings
    usecols  restrict to a subset of columns (passed to ``read_csv``)

    Two provenance columns are added: ``backup_stamp`` (snapshot time) and
    ``backup_file`` (zip it came from).
    """
    backups = list_backups() if backups is None else backups
    key = PRIMARY_KEYS.get(table) if dedupe else None

    # Ids repeat across machines, so "already seen" is tracked per machine.
    frames, seen, skipped = [], {}, []
    live = verbose and sys.stderr.isatty()  # only redraw a line on a terminal
    # Newest first, so the first copy of an id we meet is the freshest one.
    for i, bk in enumerate(reversed(backups), 1):
        if live:
            print(f'\r  {table}: {i}/{len(backups)} {bk.name}', end='', file=sys.stderr)
        try:
            with zipfile.ZipFile(bk.path) as zf:
                member = f'{table}_{bk.stamp:{STAMP_FMT}}.csv'
                if member not in zf.namelist():
                    continue
                df = _read_csv(zf, member, usecols=usecols)
        except (zipfile.BadZipFile, OSError, pd.errors.ParserError) as exc:
            skipped.append((bk.name, exc.__class__.__name__))
            continue
        if df is None or df.empty:
            continue

        if key and key in df.columns:
            known = seen.setdefault(bk.machine, set())
            df = df[~df[key].isin(known)]
            known.update(df[key].dropna())
            if df.empty:
                continue

        df.insert(0, 'machine', bk.machine)
        df.insert(1, 'backup_stamp', bk.stamp)
        df.insert(2, 'backup_file', bk.name)
        frames.append(df)

    if verbose:
        prefix = '\r' if live else ''
        print(f'{prefix}  {table}: read {len(frames)} snapshot(s)'.ljust(70), file=sys.stderr)
    if skipped and verbose:
        print(f'  {table}: skipped {len(skipped)} unreadable member(s): '
              f'{", ".join(n for n, _ in skipped[:5])}'
              f'{" ..." if len(skipped) > 5 else ""}', file=sys.stderr)

    if not frames:
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)
    if coerce:
        out = coerce_types(out)

    sort_col = 'created_at' if 'created_at' in out.columns else 'backup_stamp'
    out = out.sort_values([sort_col, 'machine', 'backup_stamp'], kind='stable')
    return out.reset_index(drop=True)


def load_tables(tables=CORE_TABLES, backups=None, **kwargs):
    """``{name: DataFrame}`` for several tables in one go."""
    backups = list_backups() if backups is None else backups
    return {t: load_table(t, backups=backups, **kwargs) for t in tables}


def load_instruments(backups=None, coerce=True):
    """The instrument master, from the newest backup that carries one.

    Unlike the other tables this file is unstamped and re-dumped whole in
    every zip, so there is nothing to accumulate.  It is an exchange-wide
    master rather than per-machine data; the ``machine`` column just records
    which machine's zip it was read out of.
    """
    backups = list_backups() if backups is None else backups
    for bk in reversed(backups):
        try:
            with zipfile.ZipFile(bk.path) as zf:
                if 'instruments.csv' not in zf.namelist():
                    continue
                df = _read_csv(zf, 'instruments.csv')
        except (zipfile.BadZipFile, OSError, pd.errors.ParserError):
            continue
        if df is None or df.empty:
            continue
        df = df.drop(columns=[c for c in df.columns if c.startswith('Unnamed')])
        df.insert(0, 'machine', bk.machine)
        df.insert(1, 'backup_stamp', bk.stamp)
        return coerce_types(df) if coerce else df
    return pd.DataFrame()


def export_daily(out_dir='daily', tables=CORE_TABLES, backups=None,
                 fix_dates=True, provenance=True, date_col='created_at',
                 verbose=True):
    """Split the tables by trading day and write one CSV per day per table.

    Produces ``<out_dir>/<YYYY-MM-DD>/<table>.csv``, the day being taken
    from *date_col* (``created_at``, the DB's own insert time -- note the
    morning backup of day N holds day N-1's trading, so this is the real
    trading day, not the backup date).

    Rows are already deduped by id, so each file is that day's complete,
    final state.  *fix_dates* runs ``fix_transposed_dates`` before writing,
    which is the default here -- an export with wrong dates in it is a trap.
    Turn it off for a byte-faithful dump; you then get a warning counting
    the suspect timestamps.  *provenance* keeps the ``backup_stamp`` /
    ``backup_file`` columns.

    Returns a manifest DataFrame of date x table x rows.
    """
    out_dir = Path(out_dir)
    backups = list_backups() if backups is None else backups
    rows = []

    for table in tables:
        # One table at a time, so only one big frame is ever in memory.
        df = load_table(table, backups=backups, verbose=verbose)
        if df.empty or date_col not in df.columns:
            if verbose:
                print(f'  {table}: nothing to export', file=sys.stderr)
            continue

        if fix_dates:
            df = fix_transposed_dates(df, reference=date_col)
        elif verbose:
            odd = sum(
                int((df[c].dt.date != df[date_col].dt.date).sum())
                for c in EXCHANGE_TIME_COLS
                if c in df.columns and df[c].dtype.kind == 'M'
            )
            if odd:
                print(f'  {table}: {odd:,} exchange timestamps disagree with '
                      f'{date_col} (likely day/month swapped) -- pass '
                      f'fix_dates=True to repair', file=sys.stderr)

        if not provenance:
            df = df.drop(columns=['backup_stamp', 'backup_file'], errors='ignore')

        for day, part in df.groupby(df[date_col].dt.date, sort=True):
            folder = out_dir / f'{day:%Y-%m-%d}'
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f'{table}.csv'
            part.to_csv(path, index=False)
            rows.append({'date': day, 'table': table, 'rows': len(part),
                         'kb': round(path.stat().st_size / 1024, 1)})

        del df  # the next table needs the memory

    manifest = pd.DataFrame(rows)
    if manifest.empty:
        return manifest

    manifest = manifest.sort_values(['date', 'table']).reset_index(drop=True)
    manifest.to_csv(out_dir / 'manifest.csv', index=False)
    return manifest


def _describe(name, df):
    print(f'\n=== {name}: {len(df):,} rows x {len(df.columns)} cols')
    if df.empty:
        return
    if 'created_at' in df.columns:
        print(f'    created_at {df["created_at"].min()}  ->  {df["created_at"].max()}')
    print(f'    columns: {", ".join(df.columns)}')
    with pd.option_context('display.width', 200, 'display.max_columns', 12):
        print(df.head(3))


if __name__ == '__main__':
    argv = sys.argv[1:]
    fix = '--raw-dates' not in argv
    argv = [a for a in argv if a != '--raw-dates']
    export = '--export' in argv
    if export:
        argv.remove('--export')

    bks = list_backups()
    per_machine = collections.Counter(b.machine for b in bks)
    print(f'{len(bks)} non-empty backups in {backup_folder}: '
          f'{bks[0].stamp:%Y-%m-%d} -> {bks[-1].stamp:%Y-%m-%d}')
    print('machines: ' + ', '.join(f'{m} ({n})' for m, n in sorted(per_machine.items())))

    if export:
        # Remaining arg, if any, is the output folder.
        out = argv[0] if argv else 'daily'
        manifest = export_daily(out, backups=bks, fix_dates=fix)
        by_table = manifest.pivot_table(index='date', columns='table',
                                        values='rows', aggfunc='sum')
        with pd.option_context('display.width', 200, 'display.max_rows', 200):
            print(f'\n{len(manifest)} files in {Path(out).resolve()} '
                  f'across {manifest["date"].nunique()} days '
                  f'({manifest["rows"].sum():,} rows)\n')
            print(by_table.fillna(0).astype(int).to_string())
    elif not argv:
        with pd.option_context('display.width', 200, 'display.max_rows', 100):
            print(list_tables(bks).to_string(index=False))
        print('\nPass table names to load them, e.g.:')
        print('  python extract_backup.py ' + ' '.join(CORE_TABLES))
        print('Or split the core tables into per-day CSVs:')
        print('  python extract_backup.py --export daily [--raw-dates]')
    else:
        for name, frame in load_tables(argv, backups=bks).items():
            _describe(name, frame)
