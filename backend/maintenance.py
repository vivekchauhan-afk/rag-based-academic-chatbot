"""
Operations CLI: retention purge, online backup, report export, and per-owner erasure.

    py -3.12 -m backend.maintenance purge
    py -3.12 -m backend.maintenance backup --dest backups/app-2026-12-05.db
    py -3.12 -m backend.maintenance export-reports --out reports.csv
    py -3.12 -m backend.maintenance erase-owner --owner-id <id>
"""

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from backend.store import AppStore
from config import APP_DB_PATH, settings


def _store() -> AppStore:
    return AppStore(APP_DB_PATH)


def cmd_purge(args) -> int:
    days = args.days if args.days is not None else settings.retention_days
    removed = _store().purge_older_than(days)
    print(json.dumps({"retention_days": days, "removed": removed}))
    return 0


def cmd_backup(args) -> int:
    dest = Path(args.dest) if args.dest else Path("backups") / f"app-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}.db"
    _store().backup_to(dest)
    print(f"Backup written to {dest.resolve()}")
    return 0


def cmd_export_reports(args) -> int:
    rows = _store().export_reports()
    fields = ["id", "category", "status", "created_at", "message_id", "description", "answer_excerpt"]
    out = open(args.out, "w", newline="", encoding="utf-8") if args.out else sys.stdout
    try:
        writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if args.out:
            out.close()
    print(f"Exported {len(rows)} reports", file=sys.stderr)
    return 0


def cmd_erase_owner(args) -> int:
    removed = _store().delete_owner_data(args.owner_id)
    print(json.dumps({"owner_id": args.owner_id, "erased": removed}))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="NIT Kurukshetra assistant maintenance tasks")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("purge", help="Delete data older than the retention period")
    p.add_argument("--days", type=int, default=None, help="Override RETENTION_DAYS")
    p.set_defaults(func=cmd_purge)

    p = sub.add_parser("backup", help="Consistent online backup of the database")
    p.add_argument("--dest", default=None)
    p.set_defaults(func=cmd_backup)

    p = sub.add_parser("export-reports", help="Export problem reports as CSV (no owner identifiers)")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_export_reports)

    p = sub.add_parser("erase-owner", help="Erase all data of one identity (data-subject request)")
    p.add_argument("--owner-id", required=True)
    p.set_defaults(func=cmd_erase_owner)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
