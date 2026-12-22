"""Rebuild the FTS table with ticker and form as indexed columns, so filtered searches are index intersections
(a ticker-filtered query over common words took 19 s when the filter ran after a corpus-wide match).

    python -m widesec.build.reindex --db index/widesec.sqlite --out index/widesec2.sqlite
"""

import argparse
import shutil
import sqlite3
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = time.time()
    shutil.copyfile(a.db, a.out)
    con = sqlite3.connect(a.out)
    con.executescript("""
    PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;
    DROP TABLE fts;
    CREATE VIRTUAL TABLE fts USING fts5(text, company, ticker, form, content='chunks', content_rowid='rowid',
                                        tokenize='porter unicode61');
    INSERT INTO fts(fts) VALUES ('rebuild');
    INSERT INTO fts(fts) VALUES ('optimize');
    """)
    con.commit()
    con.execute("VACUUM")
    con.close()
    print(f"done in {time.time() - t:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
