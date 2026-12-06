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

# Deterministic length rules by garment type (the VLM is good at describing, poor at this field).
FULL_LENGTH_BOTTOMS = {"trousers", "jeans", "palazzo", "shalwar", "joggers", "balloon", "wideleg"}


def rule_hem(garment_type, category, caption, model_hem):
    t = (garment_type or "").lower(); c = (caption or "").lower()
    if category == "bottom":
        if t in FULL_LENGTH_BOTTOMS:
            return "ankle"
        if t == "shorts":
            return "knee" if "knee" in c else "thigh"
        if t == "skirt":
            for w, h in (("floor", "ankle"), ("maxi", "ankle"), ("full-length", "ankle"), ("mid-calf", "midi"),
                         ("midi", "midi"), ("knee", "knee"), ("mini", "thigh")):
                if w in c:
                    return h
            return "midi"
        return model_hem if model_hem in HEMS else "ankle"
    if category == "dress":
        for w, h in (("floor", "ankle"), ("maxi", "ankle"), ("full-length", "ankle"), ("mid-calf", "midi"),
                     ("midi", "midi"), ("knee", "knee"), ("mini", "thigh"), ("thigh", "thigh")):
            if w in c:
                return h
        return "midi"
    # tops
    if t == "coat":
        return "knee"
    if t == "kurti":
        return "thigh"
    if "cropped" in c or "crop " in c:
        return "cropped"
    if "waist" in c and "hem" in c:
        return "waist"
    return "hip"

db = sqlite3.connect(DB)
cols = {r[1] for r in db.execute("PRAGMA table_info(garments)")}
for col in ("caption", "hem"):
    if col not in cols:
        db.execute(f"ALTER TABLE garments ADD COLUMN {col} TEXT")
        print(f"added column garments.{col}")

data = json.load(open(CAPTIONS, encoding="utf-8"))
# hand corrections (caption and/or hem) win over the model's output and survive re-captioning
OVERRIDES = os.path.join(BASE, "caption_overrides.json")
if os.path.isfile(OVERRIDES):
    for image, fix in json.load(open(OVERRIDES, encoding="utf-8")).items():
        data.setdefault(image, {}).update(fix)
OVERRIDE_HEMS = {k for k, v in (json.load(open(OVERRIDES, encoding="utf-8")).items() if os.path.isfile(OVERRIDES) else []) if "hem" in v}
n = 0
for image, d in data.items():
    row = db.execute("SELECT garment_type, category FROM garments WHERE image = ?", (image,)).fetchone()
    if row is None:
        continue
    hem = d["hem"] if d.get("hem") in HEMS and image in OVERRIDE_HEMS else rule_hem(row[0], row[1], d.get("caption"), d.get("hem"))
    cur = db.execute("UPDATE garments SET caption = ?, hem = ? WHERE image = ?", (d.get("caption"), hem, image))
    n += cur.rowcount
    print(f"{image}: hem={hem} (model said {d.get('hem')})")
db.commit()
print(f"updated {n} garments in {DB}")