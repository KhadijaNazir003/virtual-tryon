"""
Write captions.json (from caption_catalogue.py) into the site's database: garments.caption / garments.hem.
Adds the two columns if they are missing. Safe to re-run.

    python apply_captions.py                    # instance/tryon.db
    python apply_captions.py path/to/tryon.db   # another database (e.g. a copy downloaded from the Modal Volume)
"""
import json
import os
import sqlite3
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
DB = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("INSTANCE_DIR", os.path.join(BASE, "instance")), "tryon.db")
CAPTIONS = os.path.join(BASE, "captions.json")

HEMS = {"cropped", "waist", "hip", "thigh", "knee", "midi", "ankle"}

db = sqlite3.connect(DB)
cols = {r[1] for r in db.execute("PRAGMA table_info(garments)")}
for col in ("caption", "hem"):
    if col not in cols:
        db.execute(f"ALTER TABLE garments ADD COLUMN {col} TEXT")
        print(f"added column garments.{col}")

data = json.load(open(CAPTIONS, encoding="utf-8"))
n = 0
for image, d in data.items():
    hem = d.get("hem") if d.get("hem") in HEMS else None
    cur = db.execute("UPDATE garments SET caption = ?, hem = ? WHERE image = ?", (d.get("caption"), hem, image))
    n += cur.rowcount
db.commit()
print(f"updated {n} garments in {DB}")
