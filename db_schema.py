"""Postgres schema for the four core tables recovered from the RTX backups.

The types here were derived by profiling every value of every column across
all 99 snapshots, not guessed from a sample -- see the notes against the
odd ones below.  Two rules run through the whole thing:

* Identifier columns are ``text``, even when they currently hold nothing but
  digits.  ``trade_books.trade_id`` is the cautionary tale: it looks like a
  bigint until you reach the rows holding ``1781149539343029505-571640``.
  The four row ids (obid/tbid/pbid/sid) are the exception -- they are real
  sequence values and are typed ``bigint`` so they can be primary keys.
* Money and quantity columns are ``numeric`` rather than float.  Several
  carry up to 20 significant decimals from upstream float arithmetic and
  numeric stores them exactly as given.

Every table is keyed on ``(machine, <row id>)``, never the row id alone.
Each machine (RT01,
AXT, ST01, CTX, ...) runs a separate database with its
own sequences, so the ids collide freely between them -- RT01 and AXT share
163,129 sid values belonging to entirely unrelated signals.  A single-column
primary key would have silently overwritten one machine's rows with
another's on load.

Every table also gets the two provenance columns the extractor attaches,
so a row in the database can still be traced back to the zip it came from.

Usage::

    import db_ops, db_schema
    with db_ops.connect() as conn:
        db_schema.create_all(conn)
"""

from __future__ import annotations

from extract_backup import CORE_TABLES, PRIMARY_KEYS

# The backup subfolder a row came from. Half of every primary key.
IDENTITY = {
    'machine': 'text not null',
}

# Attached by extract_backup.load_table; kept so a row can be traced to its zip.
PROVENANCE = {
    'backup_stamp': 'timestamp',
    'backup_file': 'text',
}

COLUMNS = {
    'order_books': {
        'average_price': 'numeric',        # up to 17 decimals from float division
        'client_id': 'text',
        'column1': 'text',                 # empty in every snapshot; kept for fidelity
        'created_at': 'timestamptz not null',
        'exchange': 'text',
        'exchange_order_id': 'text',
        'exchange_time': 'timestamptz',    # empty in every snapshot
        'limit_price': 'numeric',
        'obid': 'bigint',                  # 1.8e9 .. 4.7e9, past int4
        'order_id': 'text',
        'order_timestamp': 'timestamptz',
        'order_type': 'text',
        'parent_order_id': 'text',         # empty in every snapshot
        'quantity': 'integer',
        'reject_reason': 'text',
        'side': 'text',
        'status': 'text',
        'symbol': 'text',
        'tag': 'text',
        'trigger_price': 'numeric',
        'updated_at': 'timestamptz',
    },
    'trade_books': {
        'client_id': 'text',
        'created_at': 'timestamptz not null',
        'exchange': 'text',
        'exchange_timestamp': 'timestamptz',
        'exchange_trade_id': 'text',
        'last_updated': 'timestamptz',
        'quantity': 'integer',
        'side': 'text',
        'symbol': 'text',
        'tbid': 'bigint',
        'timestamp': 'timestamptz',        # reserved word -- identifiers are quoted
        'trade_id': 'text',                # not always numeric, see module docstring
        'traded_price': 'numeric',
        'updated_at': 'timestamptz',
    },
    'position_books': {
        'average_price': 'numeric',
        'buy_avg_price': 'numeric',
        'buy_qty': 'integer',
        'client_id': 'text',
        'created_at': 'timestamptz not null',
        'exchange': 'text',
        'last_price': 'numeric',
        'market_value': 'numeric',
        'pbid': 'bigint',
        'pnl': 'numeric',
        'position_id': 'text',
        'product': 'text',
        'quantity': 'integer',             # signed: shorts run to -276185
        'realised_pnl': 'numeric',
        'sell_avg_price': 'numeric',
        'sell_qty': 'integer',
        'symbol': 'text',
        'unrealised_pnl': 'numeric',
        'updated_at': 'timestamptz',
    },
    'signals': {
        'client_id': 'text',
        'counter': 'bigint',               # mostly small, but reaches 1.78e9
        'created_at': 'timestamptz not null',
        'end_time': 'timestamptz',
        'exchange': 'text',
        'exchange_token': 'text',
        'execution_time': 'double precision',   # a duration in ms, not a clock time
        'info': 'text',                    # python dict repr, not valid JSON
        'limit_price': 'numeric',
        'order_id': 'text',
        'order_type': 'text',
        'packet_id': 'text',
        'pkid': 'bigint',
        'quantity': 'integer',
        'sid': 'bigint',
        'side': 'text',
        'signal_date': 'date',
        'signal_id': 'text',
        'signal_source': 'text',
        'start_time': 'timestamptz',
        'status': 'text',
        'symbol': 'text',
        'trigger_price': 'numeric',
        'updated_at': 'timestamptz',
    },
}

# How these tables actually get queried -- by day, by instrument, by account,
# and almost always narrowed to one machine.  A plain "machine" index would be
# redundant: it is already the leading column of the primary key.
INDEXES = {
    'order_books': [('machine', 'created_at'), 'created_at', 'symbol',
                    'client_id', 'status', 'order_id'],
    'trade_books': [('machine', 'created_at'), 'created_at', 'symbol',
                    'client_id', 'trade_id'],
    'position_books': [('machine', 'created_at'), 'created_at', 'symbol',
                       'client_id'],
    'signals': [('machine', 'created_at'), 'created_at', 'symbol', 'client_id',
                'signal_date', 'order_id'],
}

# signal_id is a UUID and is distinct across every machine -- RT01, AXT and
# ST01 share none of their 442,016 values between them -- so unlike sid it is
# genuinely global and earns a unique index on its own.
UNIQUE_INDEXES = {
    'signals': ['signal_id'],
}


def column_names(table):
    """Every column in insert order: machine, provenance, then source columns."""
    return list(IDENTITY) + list(PROVENANCE) + list(COLUMNS[table])


def column_types(table):
    """``{column: postgres type}`` for the whole table, machine included."""
    return {**IDENTITY, **PROVENANCE, **COLUMNS[table]}


def primary_key(table):
    """The composite key: ``('machine', <row id>)``."""
    return ('machine', PRIMARY_KEYS[table])


def ddl(table):
    """The ``CREATE TABLE`` statement for *table*."""
    cols = column_types(table)
    key = primary_key(table)
    unknown = [c for c in key if c not in cols]
    if unknown:
        raise KeyError(f'primary key column(s) {unknown} not in {table}')

    lines = [f'    "{c}" {t}' for c, t in cols.items()]
    lines.append('    primary key (' + ', '.join(f'"{c}"' for c in key) + ')')
    body = ',\n'.join(lines)
    return f'create table if not exists "{table}" (\n{body}\n)'


def index_ddl(table):
    """``CREATE INDEX`` statements for *table*. Entries may be tuples."""
    def spec(cols):
        cols = (cols,) if isinstance(cols, str) else cols
        return '_'.join(cols), ', '.join(f'"{c}"' for c in cols)

    out = []
    for cols in INDEXES.get(table, []):
        name, target = spec(cols)
        out.append(f'create index if not exists "{table}_{name}_idx" '
                   f'on "{table}" ({target})')
    for cols in UNIQUE_INDEXES.get(table, []):
        name, target = spec(cols)
        out.append(f'create unique index if not exists "{table}_{name}_uidx" '
                   f'on "{table}" ({target})')
    return out


def create_all(conn, tables=CORE_TABLES, indexes=True):
    """Create the tables (and their indexes) if they are not there already."""
    with conn.cursor() as cur:
        for table in tables:
            cur.execute(ddl(table))
            if indexes:
                for stmt in index_ddl(table):
                    cur.execute(stmt)
    conn.commit()


def drop_all(conn, tables=CORE_TABLES):
    """Drop the tables. Destructive -- every row goes with them."""
    with conn.cursor() as cur:
        for table in tables:
            cur.execute(f'drop table if exists "{table}" cascade')
    conn.commit()


if __name__ == '__main__':
    for t in CORE_TABLES:
        print(ddl(t) + ';')
        for s in index_ddl(t):
            print(s + ';')
        print()
