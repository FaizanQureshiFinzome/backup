"""Load the RTX backup tables straight from the zips into Postgres.

Nothing is written to disk on the way -- ``extract_backup`` builds the
deduped DataFrame in memory and it goes to the server over COPY.

Loading is an upsert keyed on ``(machine, row id)``, so re-running is safe
and cheap: rows already present are refreshed from the newest snapshot
rather than duplicated.  That also makes the incremental case work -- once
tomorrow's zip lands, ``--since`` the last loaded day picks up the new rows
without touching the rest.

The machine half of that key is not decoration.  Every backup subfolder is
a separate database with its own sequences, and the ids collide heavily
between them, so keying on the row id alone would make one machine's load
overwrite another's rows.

Connection settings come from ``.env``:

    DATABASE_HOSTNAME  DATABASE_PORT  DATABASE_USERNAME
    DATABASE_PASSWORD  DATABASE_NAME

Command line::

    python db_ops.py --create               # create tables + indexes
    python db_ops.py --load                 # every table, every machine
    python db_ops.py --load --since 2026-08-01
    python db_ops.py --load --machine AXT   # one machine
    python db_ops.py --load signals         # just one table
    python db_ops.py --status               # what is in the database now
    python db_ops.py --drop                 # remove the tables entirely

From Python::

    import db_ops
    with db_ops.connect() as conn:
        db_ops.create_tables(conn)
        db_ops.load_all(conn)
"""

from __future__ import annotations

import collections
import os
import sys
import textwrap
import time

import psycopg
from dotenv import load_dotenv

import db_schema
import extract_backup as eb
from extract_backup import CORE_TABLES

load_dotenv()


def dsn():
    """Connection settings from .env, with sensible local defaults."""
    missing = [k for k in ('DATABASE_NAME', 'DATABASE_USERNAME')
               if not os.getenv(k)]
    if missing:
        raise RuntimeError(f'missing in .env: {", ".join(missing)}')
    return {
        'host': os.getenv('DATABASE_HOSTNAME', 'localhost'),
        'port': int(os.getenv('DATABASE_PORT', 5432)),
        'user': os.getenv('DATABASE_USERNAME'),
        'password': os.getenv('DATABASE_PASSWORD'),
        'dbname': os.getenv('DATABASE_NAME'),
    }


def connect(**overrides):
    """Open a connection. Use as a context manager."""
    return psycopg.connect(**{**dsn(), **overrides})


def create_tables(conn, tables=CORE_TABLES):
    """Create the four tables and their indexes if they do not exist."""
    db_schema.create_all(conn, tables)


def drop_tables(conn, tables=CORE_TABLES):
    """Drop the tables. Destructive."""
    db_schema.drop_all(conn, tables)


def _rows(df, columns):
    """Frame -> row tuples with real ``None`` where pandas has NA.

    ``to_numpy(na_value=None)`` does the NaN/NaT/pd.NA flattening in one
    pass, which matters at a million rows.
    """
    return df.reindex(columns=columns).to_numpy(dtype=object, na_value=None)


def copy_into(conn, table, df, target=None):
    """Stream *df* into *target* (default *table*) with COPY."""
    columns = db_schema.column_names(table)
    target = target or table
    quoted = ', '.join(f'"{c}"' for c in columns)
    stmt = f'copy "{target}" ({quoted}) from stdin'

    with conn.cursor() as cur, cur.copy(stmt) as copy:
        for row in _rows(df, columns):
            copy.write_row(row)
    return len(df)


_DUPLICATE_HINT = (
    "This usually means two backup folders hold the same machine's zips -- "
    "a half-finished copy, or a folder renamed while keeping its old "
    "contents. Check those folders before loading.")


def check_unique_vs_db(conn, table, staging):
    """Catch rows whose unique column already belongs to another machine.

    The in-frame check cannot see this one: loading a single machine gives a
    frame with no internal duplicates, and the clash only shows up against
    what is already stored.  Runs on the staged rows, before the insert.
    """
    for col in db_schema.UNIQUE_INDEXES.get(table, []):
        with conn.cursor() as cur:
            clashes = cur.execute(
                f'select s."machine", t."machine", count(*) '
                f'from "{staging}" s join "{table}" t '
                f'  on t."{col}" = s."{col}" and t."machine" <> s."machine" '
                f'group by 1, 2 order by 3 desc').fetchall()
        if clashes:
            detail = '; '.join(f'{a} vs stored {b}: {n:,} shared {col}'
                               for a, b, n in clashes)
            raise ValueError(f'{table}.{col} must be unique across machines, '
                             f'but {detail}. {_DUPLICATE_HINT}')


def check_unique(df, table):
    """Catch cross-machine duplicates within one load before Postgres does.

    Some columns (signals.signal_id) are UUIDs and unique across every
    genuine machine, so a duplicate means two folders are serving the same
    machine's backups.  Postgres would report this as a bare UniqueViolation
    naming one value; this says which machines clash.
    """
    for col in db_schema.UNIQUE_INDEXES.get(table, []):
        if col not in df.columns:
            continue
        dup = df[df.duplicated(col, keep=False)]
        if dup.empty:
            continue
        pairs = (dup.groupby(col)['machine'].agg(lambda s: tuple(sorted(set(s))))
                 .value_counts())
        detail = '; '.join(f'{" + ".join(m)}: {n:,} shared {col}'
                           for m, n in pairs.items())
        sample = dup.iloc[0]
        raise ValueError(
            f'{table}.{col} is meant to be unique across machines but '
            f'{len(dup):,} rows collide -- {detail}. '
            f'Example {col}={sample[col]!r}. {_DUPLICATE_HINT}')


def load_table(conn, table, backups=None, fix_dates=True, verbose=True):
    """Pull *table* out of every zip and upsert it into Postgres.

    Goes via an unlogged staging table so the whole load is one COPY plus
    one INSERT ... ON CONFLICT, instead of a million round trips.  Returns
    a summary dict.
    """
    t0 = time.time()
    df = eb.load_table(table, backups=backups, verbose=verbose)
    if df.empty:
        if verbose:
            print(f'  {table}: nothing to load', file=sys.stderr)
        return {'table': table, 'rows': 0, 'inserted': 0, 'updated': 0,
                'seconds': 0.0}

    if fix_dates:
        df = eb.fix_transposed_dates(df)
    check_unique(df, table)

    key = db_schema.primary_key(table)          # ('machine', <row id>)
    columns = db_schema.column_names(table)
    conflict = ', '.join(f'"{c}"' for c in key)
    updates = ', '.join(f'"{c}" = excluded."{c}"' for c in columns if c not in key)
    staging = f'_stg_{table}'

    with conn.cursor() as cur:
        before = cur.execute(f'select count(*) from "{table}"').fetchone()[0]
        # Unlogged + dropped on commit: never hits the WAL, never survives.
        cur.execute(f'create unlogged table "{staging}" '
                    f'(like "{table}" including defaults)')

    copy_into(conn, table, df, target=staging)
    check_unique_vs_db(conn, table, staging)

    with conn.cursor() as cur:
        quoted = ', '.join(f'"{c}"' for c in columns)
        # The staging table can hold the same (machine, id) twice only if a
        # snapshot did, which it cannot -- ids are unique within a snapshot
        # and load_table already deduped across them, per machine.
        cur.execute(f'insert into "{table}" ({quoted}) '
                    f'select {quoted} from "{staging}" '
                    f'on conflict ({conflict}) do update set {updates}')
        affected = cur.rowcount
        cur.execute(f'drop table "{staging}"')
        after = cur.execute(f'select count(*) from "{table}"').fetchone()[0]
    conn.commit()

    inserted = after - before
    result = {'table': table, 'rows': len(df), 'inserted': inserted,
              'updated': affected - inserted, 'seconds': round(time.time() - t0, 1)}
    if verbose:
        print(f'  {table}: {result["rows"]:,} rows -> '
              f'{result["inserted"]:,} new, {result["updated"]:,} updated '
              f'({result["seconds"]}s)', file=sys.stderr)
    return result


def load_all(conn, tables=CORE_TABLES, since=None, until=None, machines=None,
             fix_dates=True, verbose=True):
    """Load several tables. Returns one summary dict per table."""
    backups = eb.list_backups(start=since, end=until, machines=machines)
    if not backups:
        raise RuntimeError('no backups matched those filters')
    if verbose:
        counts = collections.Counter(b.machine for b in backups)
        print(f'{len(backups)} snapshots '
              f'({backups[0].stamp:%Y-%m-%d} -> {backups[-1].stamp:%Y-%m-%d}) '
              f'from ' + ', '.join(f'{m} ({n})' for m, n in sorted(counts.items())),
              file=sys.stderr)
    # One table at a time so only one big frame is resident.
    return [load_table(conn, t, backups=backups, fix_dates=fix_dates,
                       verbose=verbose) for t in tables]


def status(conn, tables=CORE_TABLES, by_machine=False):
    """Row count and date span currently held in each table."""
    out = []
    span = 'count(*), min("created_at"), max("created_at")'
    with conn.cursor() as cur:
        for table in tables:
            exists = cur.execute(
                'select to_regclass(%s) is not null', (table,)).fetchone()[0]
            if not exists:
                out.append({'table': table, 'machine': None, 'rows': None})
                continue
            if by_machine:
                sql = (f'select "machine", {span} from "{table}" '
                       f'group by 1 order by 1')
            else:
                sql = f'select null, {span} from "{table}"'
            rows = cur.execute(sql).fetchall()
            if not rows:                      # by_machine on an empty table
                rows = [(None, 0, None, None)]
            for machine, n, lo, hi in rows:
                out.append({'table': table, 'machine': machine, 'rows': n,
                            'first': lo, 'last': hi})
    return out


def _print_status(conn, by_machine=False):
    for row in status(conn, by_machine=by_machine):
        label = (f'{row["table"]} / {row["machine"]}' if row['machine']
                 else row['table'])
        if row['rows'] is None:
            print(f'  {label:24s} (table does not exist)')
        elif row['rows'] == 0:
            print(f'  {label:24s} empty')
        else:
            print(f'  {label:24s} {row["rows"]:>10,} rows  '
                  f'{row["first"]:%Y-%m-%d} -> {row["last"]:%Y-%m-%d}')


if __name__ == '__main__':
    argv = sys.argv[1:]

    def take(flag, default=None):
        if flag in argv:
            i = argv.index(flag)
            argv.pop(i)
            return argv.pop(i)
        return default

    since = take('--since')
    until = take('--until')
    machine = take('--machine')
    by_machine = '--by-machine' in argv
    raw_dates = '--raw-dates' in argv
    actions = {a for a in argv if a.startswith('--')} - {'--raw-dates',
                                                         '--by-machine'}
    wanted = [a for a in argv if not a.startswith('--')] or list(CORE_TABLES)

    unknown = [t for t in wanted if t not in CORE_TABLES]
    if unknown:
        sys.exit(f'unknown table(s): {", ".join(unknown)}\n'
                 f'choose from: {", ".join(CORE_TABLES)}')

    if not actions:
        usage = __doc__.split('Command line::')[1].split('From Python')[0]
        print(textwrap.dedent(usage).strip())
        sys.exit(0)

    with connect() as conn:
        print(f'connected to {dsn()["dbname"]} at {dsn()["host"]}:{dsn()["port"]}')

        if '--drop' in actions:
            drop_tables(conn, wanted)
            print(f'dropped: {", ".join(wanted)}')

        if '--create' in actions:
            create_tables(conn, wanted)
            print(f'created: {", ".join(wanted)}')

        if '--load' in actions:
            create_tables(conn, wanted)   # no-op if they are already there
            results = load_all(conn, wanted, since=since, until=until,
                               machines=[machine] if machine else None,
                               fix_dates=not raw_dates)
            total = sum(r['rows'] for r in results)
            print(f'\nloaded {total:,} rows in '
                  f'{sum(r["seconds"] for r in results):.0f}s')

        if actions & {'--status', '--load', '--create'}:
            print('\ndatabase now holds:')
            _print_status(conn, by_machine=by_machine or '--status' in actions)
