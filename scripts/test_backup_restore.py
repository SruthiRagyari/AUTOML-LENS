"""Verify that a SQLite backup can be created and restored with intact row counts."""
import sqlite3
import tempfile
from pathlib import Path


def verify_backup_restore(db_path: Path) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        backup_file = Path(tmp) / "backup.db"
        restored_file = Path(tmp) / "restored.db"

        src = sqlite3.connect(str(db_path))
        dst = sqlite3.connect(str(backup_file))
        with dst:
            src.backup(dst)
        orig_tables = {
            r[0]: src.execute(f"SELECT COUNT(*) FROM '{r[0]}'").fetchone()[0]
            for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        dst.close()
        src.close()

        # Restore into a separate file and verify every table count matches
        b_conn = sqlite3.connect(str(backup_file))
        r_conn = sqlite3.connect(str(restored_file))
        with r_conn:
            b_conn.backup(r_conn)
        b_conn.close()

        restored_tables = {
            r[0]: r_conn.execute(f"SELECT COUNT(*) FROM '{r[0]}'").fetchone()[0]
            for r in r_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        r_conn.close()

        assert orig_tables == restored_tables, f"Mismatch: {orig_tables} != {restored_tables}"
        return restored_tables


if __name__ == "__main__":
    default_db = Path(__file__).resolve().parents[1] / "backend" / "automl_lens.db"
    counts = verify_backup_restore(default_db)
    print("BACKUP RESTORE VERIFIED OK:", counts)
