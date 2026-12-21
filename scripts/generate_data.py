"""Build the sample banking dataset with deliberately injected load problems.

Creates data/bank.duckdb with four tables:
    customers, accounts, source_transactions, target_transactions
and data/injected_issues.json, the answer key listing every injected problem.

`target_transactions` is a copy of `source_transactions` as if loaded by a
nightly ETL batch, then damaged in five ways that mirror real warehouse loads:
    1. rows missing from target          (dropped / rejected records)
    2. amounts that differ from source   (rounding / truncation in a transform)
    3. duplicate txn_ids in target       (a batch partly re-run)
    4. NULL currency in target           (a failed lookup / mapping)
    5. orphan rows in target             (txn_ids that never existed in source)

All five issue sets are disjoint (no txn_id is affected by more than one issue),
so each count in the answer key can be checked on its own.

Reproducible: a fixed seed gives identical output on every run.
Usage:  python scripts/generate_data.py      (or: make data)
"""

from __future__ import annotations

import csv
import json
import random
import sys
import tempfile
from datetime import date, datetime, time, timedelta
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal
from pathlib import Path

import duckdb

# Allow `python scripts/generate_data.py` from the project root to import `app`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import DATA_DIR, DB_PATH, INJECTED_ISSUES_PATH  # noqa: E402

SEED = 42
START_DATE = date(2026, 9, 1)
END_DATE = date(2026, 11, 30)
CURRENCY = "GBP"  # one currency, so totals are meaningful and NULLs stand out

N_CUSTOMERS = 200
N_ACCOUNTS = 300
N_SOURCE_TXNS = 20_000

# How many rows each problem affects.
N_MISSING = 40
N_AMOUNT_MISMATCH = 25
N_DUPLICATES = 15
N_NULL_CURRENCY = 10
N_ORPHANS = 5
DUPLICATE_BATCH_DATE = date(2026, 11, 14)  # the batch that was partly loaded twice

# Fake reference data: clearly made-up names, real-sounding cities.
FIRST_NAMES = [
    "Aarav", "Maya", "Liam", "Zara", "Noah", "Isla", "Kabir", "Ava", "Ethan", "Leah",
    "Rohan", "Sofia", "Omar", "Nina", "Arjun", "Chloe", "Ivan", "Priya", "Lucas", "Hana",
    "Dev", "Emma", "Samir", "Grace", "Theo", "Anika", "Felix", "Mira", "Jonah", "Tara",
]
LAST_NAMES = [
    "Ashford", "Bellamy", "Castell", "Dunmore", "Everly", "Fairbank", "Greaves", "Hollis",
    "Ironside", "Jarrow", "Kestrel", "Lindqvist", "Marlow", "Northcott", "Oakley", "Pemberton",
    "Quill", "Ravensworth", "Stroud", "Thorne", "Underhill", "Vance", "Whitlock", "Yardley",
]
CITIES = ["London", "Manchester", "Birmingham", "Leeds", "Glasgow", "Bristol", "Edinburgh", "Cardiff"]
SEGMENTS = (["Retail", "Premium", "Business"], [0.70, 0.20, 0.10])
ACCOUNT_TYPES = (["Savings", "Current", "Card"], [0.30, 0.35, 0.35])
STATUSES = (["Active", "Dormant", "Closed"], [0.88, 0.07, 0.05])

# Which channels each account type uses, and with what weight.
CHANNELS_BY_ACCOUNT = {
    "Card": (["Card", "Online"], [0.80, 0.20]),
    "Current": (["Transfer", "ATM", "Online"], [0.45, 0.30, 0.25]),
    "Savings": (["Transfer", "ATM", "Online"], [0.60, 0.25, 0.15]),
}
SPEND_CATEGORIES = ["Groceries", "Dining", "Travel", "Fuel", "Electronics", "Utilities", "Entertainment", "Healthcare"]
CATEGORY_BY_CHANNEL = {"Transfer": "Funds Transfer", "ATM": "Cash Withdrawal"}  # Card/Online: a spend category


def money(cents: int) -> Decimal:
    """Integer cents -> Decimal with exactly 2 places (no float rounding errors)."""
    return Decimal(cents).scaleb(-2)


def random_date(rng: random.Random, start: date, end: date) -> date:
    return start + timedelta(days=rng.randint(0, (end - start).days))


def random_amount_cents(rng: random.Random, channel: str) -> int:
    """Plausible amount for a channel, in cents."""
    if channel == "ATM":
        return rng.choice(range(20, 501, 20)) * 100  # cash in multiples of 20
    if channel == "Transfer":
        return int(rng.lognormvariate(6.0, 0.9) * 100) + 1_000  # ~£10 to a few £1000s
    if channel == "Online":
        return int(rng.lognormvariate(3.8, 0.8) * 100) + 199
    return int(rng.lognormvariate(3.4, 0.9) * 100) + 99  # Card: mostly small purchases


def build_customers(rng: random.Random) -> list[dict]:
    rows = []
    for i in range(1, N_CUSTOMERS + 1):
        rows.append({
            "customer_id": f"C{i:04d}",
            "full_name": f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}",
            "city": rng.choice(CITIES),
            "segment": rng.choices(*SEGMENTS)[0],
            "created_date": random_date(rng, date(2015, 1, 1), date(2025, 12, 31)),
        })
    return rows


def build_accounts(rng: random.Random, customers: list[dict]) -> list[dict]:
    # Every customer gets one account; the remaining accounts go to random customers.
    owners = list(customers) + rng.choices(customers, k=N_ACCOUNTS - len(customers))
    rows = []
    for i, owner in enumerate(owners, start=1):
        opened_from = max(owner["created_date"], date(2015, 1, 1))
        rows.append({
            "account_id": f"A{i:05d}",
            "customer_id": owner["customer_id"],
            "account_type": rng.choices(*ACCOUNT_TYPES)[0],
            "opened_date": random_date(rng, opened_from, date(2026, 8, 31)),
            "status": rng.choices(*STATUSES)[0],
        })
    return rows


def build_source_transactions(rng: random.Random, accounts: list[dict]) -> list[dict]:
    # Closed accounts don't transact.
    live = [a for a in accounts if a["status"] != "Closed"]
    rows = []
    for _ in range(N_SOURCE_TXNS):
        account = rng.choice(live)
        channel = rng.choices(*CHANNELS_BY_ACCOUNT[account["account_type"]])[0]
        rows.append({
            "account_id": account["account_id"],
            "txn_date": random_date(rng, START_DATE, END_DATE),
            "amount": money(random_amount_cents(rng, channel)),
            "currency": CURRENCY,
            "channel": channel,
            "merchant_category": CATEGORY_BY_CHANNEL.get(channel) or rng.choice(SPEND_CATEGORIES),
        })
    # Like a real core system, IDs increase with time: sort by date, then number them.
    rows.sort(key=lambda r: r["txn_date"])  # stable sort, so the order is reproducible
    return [{"txn_id": f"T{i:07d}", **r} for i, r in enumerate(rows, start=1)]


def batch_for(txn_date: date, rng: random.Random, rerun: bool = False) -> tuple[str, datetime]:
    """Nightly batch: loads the day's transactions at ~02:00 the next morning."""
    batch_id = f"B{txn_date:%Y%m%d}" + ("_R" if rerun else "")
    base = datetime.combine(txn_date + timedelta(days=1), time(2, 0))
    offset = timedelta(hours=7) if rerun else timedelta(0)  # the re-run happened later that morning
    return batch_id, base + offset + timedelta(seconds=rng.randint(0, 1800))


def build_target_with_issues(rng: random.Random, source: list[dict], accounts: list[dict]) -> tuple[list[dict], dict]:
    """Copy source into target, then inject the five problems. Returns (target_rows, answer_key)."""
    # Pick disjoint txn_id sets for issues 1-4 (orphans are brand-new IDs).
    dup_pool = [r for r in source if r["txn_date"] == DUPLICATE_BATCH_DATE]
    dup_rows = rng.sample(dup_pool, N_DUPLICATES)
    used = {r["txn_id"] for r in dup_rows}

    # Amount errors must actually change the value: pick amounts whose cents don't end in 0,
    # so both truncation (drop cents) and 1-decimal rounding produce a different number.
    mismatch_pool = [r for r in source if r["txn_id"] not in used and int(r["amount"] * 100) % 10 != 0]
    mismatch_rows = rng.sample(mismatch_pool, N_AMOUNT_MISMATCH)
    used |= {r["txn_id"] for r in mismatch_rows}

    rest = [r for r in source if r["txn_id"] not in used]
    picked = rng.sample(rest, N_MISSING + N_NULL_CURRENCY)
    missing_rows, null_rows = picked[:N_MISSING], picked[N_MISSING:]

    missing_ids = {r["txn_id"] for r in missing_rows}
    null_ids = {r["txn_id"] for r in null_rows}
    dup_ids = {r["txn_id"] for r in dup_rows}
    mismatch_by_id: dict[str, tuple[Decimal, str]] = {}
    for n, r in enumerate(mismatch_rows):
        if n % 2 == 0:
            mismatch_by_id[r["txn_id"]] = (r["amount"].quantize(Decimal("1"), rounding=ROUND_DOWN).quantize(Decimal("0.01")), "truncated_to_whole_units")
        else:
            mismatch_by_id[r["txn_id"]] = (r["amount"].quantize(Decimal("0.1"), rounding=ROUND_HALF_UP).quantize(Decimal("0.01")), "rounded_to_1_decimal")

    target: list[dict] = []
    for r in source:
        if r["txn_id"] in missing_ids:
            continue  # issue 1: never loaded
        row = dict(r)
        row["load_batch_id"], row["loaded_at"] = batch_for(r["txn_date"], rng)
        if r["txn_id"] in mismatch_by_id:
            row["amount"] = mismatch_by_id[r["txn_id"]][0]  # issue 2
        if r["txn_id"] in null_ids:
            row["currency"] = None  # issue 4
        target.append(row)
        if r["txn_id"] in dup_ids:
            again = dict(row)  # issue 3: same record loaded again by a re-run of the batch
            again["load_batch_id"], again["loaded_at"] = batch_for(r["txn_date"], rng, rerun=True)
            target.append(again)

    # Issue 5: orphans, rows in target whose txn_id never existed in source.
    live = [a for a in accounts if a["status"] != "Closed"]
    orphan_rows = []
    for i in range(1, N_ORPHANS + 1):
        account = rng.choice(live)
        channel = rng.choices(*CHANNELS_BY_ACCOUNT[account["account_type"]])[0]
        txn_date = random_date(rng, START_DATE, END_DATE)
        row = {
            "txn_id": f"T9{i:06d}",  # outside the source ID range
            "account_id": account["account_id"],
            "txn_date": txn_date,
            "amount": money(random_amount_cents(rng, channel)),
            "currency": CURRENCY,
            "channel": channel,
            "merchant_category": CATEGORY_BY_CHANNEL.get(channel) or rng.choice(SPEND_CATEGORIES),
        }
        row["load_batch_id"], row["loaded_at"] = batch_for(txn_date, rng)
        orphan_rows.append(row)
        target.append(row)

    target.sort(key=lambda r: (r["loaded_at"], r["txn_id"]))

    def summarise(rows: list[dict], description: str, fields: list[str], **extra) -> dict:
        rows = sorted(rows, key=lambda r: r["txn_id"])
        by_month: dict[str, int] = {}
        for r in rows:
            key = r["txn_date"].strftime("%Y-%m")
            by_month[key] = by_month.get(key, 0) + 1
        return {
            "count": len(rows),
            "description": description,
            **extra,
            "by_month": dict(sorted(by_month.items())),
            "rows": [{f: _jsonable(r[f]) for f in fields} for r in rows],
        }

    answer_key = {
        "missing_in_target": summarise(
            missing_rows, "Source rows with no matching txn_id in target.",
            ["txn_id", "txn_date", "account_id", "amount"]),
        "amount_mismatch": summarise(
            [{**r, "source_amount": r["amount"], "target_amount": mismatch_by_id[r["txn_id"]][0],
              "error_type": mismatch_by_id[r["txn_id"]][1]} for r in mismatch_rows],
            "txn_id in both tables but target amount differs from source.",
            ["txn_id", "txn_date", "source_amount", "target_amount", "error_type"]),
        "duplicate_txn_ids": summarise(
            dup_rows, "txn_ids that appear twice in target (original batch + re-run).",
            ["txn_id", "txn_date"],
            original_batch_id=f"B{DUPLICATE_BATCH_DATE:%Y%m%d}",
            rerun_batch_id=f"B{DUPLICATE_BATCH_DATE:%Y%m%d}_R",
            extra_rows_in_target=len(dup_rows)),
        "null_currency": summarise(
            null_rows, "Target rows where currency is NULL (source has a value).",
            ["txn_id", "txn_date"]),
        "orphans_in_target": summarise(
            orphan_rows, "Target rows whose txn_id does not exist in source.",
            ["txn_id", "txn_date", "account_id", "amount"]),
    }
    return target, answer_key


def _jsonable(value):
    if isinstance(value, Decimal):
        return str(value)  # keep exact cents, e.g. "12.30"
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


# --- Writing to DuckDB ------------------------------------------------------

SCHEMA = {
    "customers": """
        customer_id VARCHAR PRIMARY KEY, full_name VARCHAR NOT NULL, city VARCHAR NOT NULL,
        segment VARCHAR NOT NULL, created_date DATE NOT NULL""",
    "accounts": """
        account_id VARCHAR PRIMARY KEY, customer_id VARCHAR NOT NULL REFERENCES customers(customer_id),
        account_type VARCHAR NOT NULL, opened_date DATE NOT NULL, status VARCHAR NOT NULL""",
    "source_transactions": """
        txn_id VARCHAR PRIMARY KEY, account_id VARCHAR NOT NULL, txn_date DATE NOT NULL,
        amount DECIMAL(12,2) NOT NULL, currency VARCHAR NOT NULL, channel VARCHAR NOT NULL,
        merchant_category VARCHAR NOT NULL""",
    # No primary key on target: a warehouse landing table doesn't enforce one,
    # which is exactly how duplicates and NULLs get in.
    "target_transactions": """
        txn_id VARCHAR, account_id VARCHAR, txn_date DATE, amount DECIMAL(12,2), currency VARCHAR,
        channel VARCHAR, merchant_category VARCHAR, load_batch_id VARCHAR, loaded_at TIMESTAMP""",
}


def load_table(con: duckdb.DuckDBPyConnection, name: str, rows: list[dict], tmp_dir: Path) -> None:
    """Create the table and bulk-load rows through a temporary CSV (much faster than row inserts)."""
    con.execute(f"CREATE TABLE {name} ({SCHEMA[name]})")
    columns = list(rows[0].keys())
    path = tmp_dir / f"{name}.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for r in rows:
            writer.writerow(["" if r[c] is None else _jsonable(r[c]) for c in columns])
    # Empty CSV fields become NULL; column types come from the table definition.
    con.execute(f"INSERT INTO {name} SELECT * FROM read_csv(?, header=true, all_varchar=true)", [str(path)])


def main() -> None:
    rng = random.Random(SEED)
    customers = build_customers(rng)
    accounts = build_accounts(rng, customers)
    source = build_source_transactions(rng, accounts)
    target, issues = build_target_with_issues(rng, source, accounts)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp_db = DB_PATH.with_suffix(".duckdb.tmp")
    tmp_db.unlink(missing_ok=True)

    # Build into a temp file, then swap it in, so a failed run never leaves a half-built DB.
    with tempfile.TemporaryDirectory() as tmp, duckdb.connect(str(tmp_db)) as con:
        for name, rows in [("customers", customers), ("accounts", accounts),
                           ("source_transactions", source), ("target_transactions", target)]:
            load_table(con, name, rows, Path(tmp))
        counts = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in SCHEMA}
        con.execute("CHECKPOINT")
    tmp_db.replace(DB_PATH)

    answer_key = {
        "seed": SEED,
        "date_range": {"start": START_DATE.isoformat(), "end": END_DATE.isoformat()},
        "currency": CURRENCY,
        "row_counts": counts,
        "issues": issues,
    }
    INJECTED_ISSUES_PATH.write_text(json.dumps(answer_key, indent=2) + "\n")

    print(f"Wrote {DB_PATH.relative_to(DB_PATH.parent.parent)}")
    for table, n in counts.items():
        print(f"  {table:<22}{n:>7,} rows")
    print(f"Wrote {INJECTED_ISSUES_PATH.relative_to(DB_PATH.parent.parent)}")
    for name, info in issues.items():
        print(f"  {name:<22}{info['count']:>7}")


if __name__ == "__main__":
    main()
