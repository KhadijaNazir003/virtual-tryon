"""
Fitting Room - a virtual try-on website.

Run:   .venv\\Scripts\\python app.py      then open http://127.0.0.1:5000
The try-on model itself lives in tryon_model.py (currently a stub).
"""
import os, json
import secrets
import sqlite3
import uuid
from datetime import datetime
from functools import wraps

from flask import (Flask, abort, flash, g, jsonify, redirect, render_template,
                   request, send_from_directory, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

import catalogue_seed
import tryon_model

BASE = os.path.dirname(os.path.abspath(__file__))
INSTANCE = os.environ.get("INSTANCE_DIR") or os.path.join(BASE, "instance")  # set on Modal: a Volume
DB_PATH = os.path.join(INSTANCE, "tryon.db")
UPLOADS = os.path.join(INSTANCE, "uploads")      # person photos (private)
RESULTS = os.path.join(INSTANCE, "results")      # model outputs (private)
GARMENT_DIR = os.path.join(BASE, "static", "garments")
ALLOWED_EXT = {"png", "jpg", "jpeg", "webp"}

for d in (INSTANCE, UPLOADS, RESULTS, GARMENT_DIR):
    os.makedirs(d, exist_ok=True)


def _secret_key():
    path = os.path.join(INSTANCE, "secret_key")
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.write(secrets.token_hex(32))
    with open(path) as f:
        return f.read().strip()


app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.environ.get("SECRET_KEY") or _secret_key(),
    MAX_CONTENT_LENGTH=12 * 1024 * 1024,  # 12 MB uploads
)
if os.environ.get("SPACE_ID"):
    # On Hugging Face Spaces the site is shown inside an iframe on huggingface.co,
    # so the login cookie must be allowed in a cross-site frame (HTTPS only).
    app.config.update(SESSION_COOKIE_SAMESITE="None", SESSION_COOKIE_SECURE=True)

# --------------------------------------------------------------------------- #
# Database
# --------------------------------------------------------------------------- #
SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    is_admin INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS profiles (
    user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    full_name TEXT, gender TEXT, age INTEGER,
    height_cm REAL, weight_kg REAL,
    body_shape TEXT, fit_pref TEXT, top_size TEXT, bottom_size TEXT,
    photo TEXT, updated_at TEXT
);
CREATE TABLE IF NOT EXISTS favorites (
    user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
    garment_id INTEGER REFERENCES garments(id) ON DELETE CASCADE,
    PRIMARY KEY (user_id, garment_id)
);
CREATE TABLE IF NOT EXISTS tryons (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
    person_image TEXT NOT NULL,
    top_id INTEGER REFERENCES garments(id) ON DELETE SET NULL,
    bottom_id INTEGER REFERENCES garments(id) ON DELETE SET NULL,
    top_size TEXT, bottom_size TEXT,
    status TEXT NOT NULL,            -- 'awaiting_model' | 'done' | 'failed'
    result_image TEXT, message TEXT,
    created_at TEXT NOT NULL,
    dress_id INTEGER REFERENCES garments(id) ON DELETE SET NULL,
    dress_size TEXT
);
"""

GARMENTS_TABLE = """
CREATE TABLE {name} (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    category TEXT NOT NULL CHECK (category IN ('top','bottom','dress')),
    garment_type TEXT NOT NULL,
    gender TEXT NOT NULL CHECK (gender IN ('women','men','unisex')),
    color TEXT, color_hex TEXT, fabric TEXT, description TEXT,
    sizes TEXT, image TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);
"""
CATEGORIES = ("top", "bottom", "dress")
MODEL_CATEGORY = {"top": "upper_body", "bottom": "lower_body", "dress": "dresses"}
# garment length on the body, as the try-on model's mask expects it (SKU data)
HEMS = ("cropped", "waist", "hip", "thigh", "knee", "midi", "ankle")


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


@app.teardown_appcontext
def close_db(_exc):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    db = sqlite3.connect(DB_PATH)
    db.execute("PRAGMA foreign_keys = OFF")
    table = db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='garments'").fetchone()
    if table is None:
        db.executescript(GARMENTS_TABLE.format(name="garments"))
    elif "'dress'" not in table[0]:
        # upgrade from the first version (tops/bottoms only) without losing data
        db.executescript(GARMENTS_TABLE.format(name="garments_new") + """
            INSERT INTO garments_new SELECT id, name, category, garment_type, gender, color, color_hex,
                fabric, description, sizes, image, active, created_at FROM garments;
            DROP TABLE garments;
            ALTER TABLE garments_new RENAME TO garments;""")
    db.executescript(SCHEMA)
    # SKU data for the try-on model (filled by caption_catalogue.py / apply_captions.py or the Manage page)
    cols = {r[1] for r in db.execute("PRAGMA table_info(garments)")}
    for col in ("caption", "hem"):
        if col not in cols:
            db.execute(f"ALTER TABLE garments ADD COLUMN {col} TEXT")
    db.commit()
    cols = {r[1] for r in db.execute("PRAGMA table_info(tryons)")}
    for col, typ in (("dress_id", "INTEGER REFERENCES garments(id) ON DELETE SET NULL"), ("dress_size", "TEXT")):
        if col not in cols:
            db.execute(f"ALTER TABLE tryons ADD COLUMN {col} {typ}")
    db.execute("PRAGMA foreign_keys = ON")

    # remove the old drawn placeholder garments (seed_*.svg)
    old = [r[0] for r in db.execute("SELECT id FROM garments WHERE image LIKE 'seed\\_%' ESCAPE '\\'")]
    for gid in old:
        db.execute("DELETE FROM garments WHERE id = ?", (gid,))
        db.execute("UPDATE tryons SET top_id = NULL WHERE top_id = ?", (gid,))
        db.execute("UPDATE tryons SET bottom_id = NULL WHERE bottom_id = ?", (gid,))

    existing = {r[0] for r in db.execute("SELECT image FROM garments")}
    now = _now()
    for item in catalogue_seed.build(GARMENT_DIR, existing):
        db.execute(
            "INSERT INTO garments (name, category, garment_type, gender, color, color_hex,"
            " fabric, description, sizes, image, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (item["name"], item["category"], item["type"], item["gender"], item["color"],
             item["hex"], item["fabric"], item["description"], item["sizes"],
             item["image"], now))
    db.commit()
        # SKU data: caption_overrides.json is the source of truth for caption/hem; applied on every start
    overrides = os.path.join(BASE, "caption_overrides.json")
    if os.path.isfile(overrides):
        with open(overrides, encoding="utf-8") as f:
            for image, fix in json.load(f).items():
                db.execute("UPDATE garments SET caption = COALESCE(?, caption), hem = COALESCE(?, hem) WHERE image = ?",
                           (fix.get("caption"), fix.get("hem"), image))
        db.commit()
    db.close()


def _now():
    return datetime.now().isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# Helpers: auth, CSRF, files
# --------------------------------------------------------------------------- #
def current_user():
    uid = session.get("user_id")
    if uid is None:
        return None
    if "user" not in g:
        g.user = get_db().execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
        if g.user is None:
            session.clear()
    return g.user


def current_profile():
    user = current_user()
    if not user:
        return None
    return get_db().execute("SELECT * FROM profiles WHERE user_id = ?", (user["id"],)).fetchone()


def profile_complete(p):
    return bool(p and p["full_name"] and p["gender"] and p["age"] and p["height_cm"] and p["weight_kg"])


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not current_user():
            if request.path.startswith("/api/"):
                return jsonify(error="Please log in first.", login=url_for("login")), 401
            flash("Please log in to continue.", "info")
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)
    return wrapped


def admin_required(view):
    @wraps(view)
    @login_required
    def wrapped(*args, **kwargs):
        if not current_user()["is_admin"]:
            abort(403)
        return view(*args, **kwargs)
    return wrapped


def csrf_token():
    if "csrf" not in session:
        session["csrf"] = secrets.token_urlsafe(32)
    return session["csrf"]


@app.before_request
def check_csrf():
    if request.method == "POST":
        sent = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token")
        if not sent or not secrets.compare_digest(sent, session.get("csrf", "")):
            if request.path.startswith("/api/"):
                return jsonify(error="Your session expired. Please refresh the page."), 400
            flash("Your session expired. Please try again.", "error")
            return redirect(request.url)


def _is_image(file_storage):
    """Check extension and magic bytes (PNG / JPEG / WEBP)."""
    name = (file_storage.filename or "").lower()
    if "." not in name or name.rsplit(".", 1)[1] not in ALLOWED_EXT:
        return False
    head = file_storage.stream.read(12)
    file_storage.stream.seek(0)
    return (head.startswith(b"\x89PNG") or head.startswith(b"\xff\xd8\xff")
            or (head[:4] == b"RIFF" and head[8:12] == b"WEBP"))


def save_image(file_storage, folder, prefix):
    ext = file_storage.filename.rsplit(".", 1)[1].lower()
    name = f"{prefix}_{uuid.uuid4().hex[:12]}.{ext}"
    file_storage.save(os.path.join(folder, name))
    return name


def remove_file(folder, name):
    if name:
        try:
            os.remove(os.path.join(folder, name))
        except OSError:
            pass


def garment_dict(row):
    if row is None:
        return None
    return {
        "id": row["id"], "name": row["name"], "category": row["category"],
        "type": row["garment_type"], "type_label": catalogue_seed.TYPE_LABELS.get(row["garment_type"], row["garment_type"].title()),
        "gender": row["gender"], "color": row["color"], "color_hex": row["color_hex"],
        "fabric": row["fabric"], "description": row["description"],
        "caption": row["caption"] if "caption" in row.keys() else None,
        "hem": row["hem"] if "hem" in row.keys() else None,
        "sizes": [s for s in (row["sizes"] or "").split(",") if s],
        "image": garment_image_url(row["image"]),
    }


def garment_image_url(image):
    """Web thumbnail if one exists, otherwise the original file."""
    thumb = catalogue_seed.thumb_name(image)
    if os.path.exists(os.path.join(GARMENT_DIR, "thumbs", thumb)):
        return url_for("static", filename="garments/thumbs/" + thumb)
    return url_for("static", filename="garments/" + image)


def get_garment(gid):
    if not gid:
        return None
    return get_db().execute("SELECT * FROM garments WHERE id = ? AND active = 1", (gid,)).fetchone()


def selection_payload():
    sel = session.get("selection", {})
    return {c: garment_dict(get_garment(sel.get(c))) for c in CATEGORIES}


@app.context_processor
def inject_globals():
    return {
        "csrf_token": csrf_token,
        "user": current_user(),
        "profile": current_profile(),
        "selection": selection_payload(),
        "model_status": tryon_model.model_status(),
        "thumb": garment_image_url,
    }


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
@app.route("/")
def index():
    db = get_db()
    featured = [garment_dict(r) for r in db.execute(
        "SELECT * FROM garments WHERE active = 1 ORDER BY RANDOM() LIMIT 8")]
    hero = []
    for cat in ("top", "dress", "bottom"):
        r = db.execute("SELECT * FROM garments WHERE active = 1 AND category = ? ORDER BY id LIMIT 1", (cat,)).fetchone()
        if r:
            hero.append(garment_dict(r))
    return render_template("index.html", featured=featured, hero=hero)


@app.route("/register", methods=["GET", "POST"])
def register():
    if current_user():
        return redirect(url_for("profile"))
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        pw = request.form.get("password", "")
        pw2 = request.form.get("password2", "")
        error = None
        if "@" not in email or "." not in email.split("@")[-1]:
            error = "Please enter a valid email address."
        elif len(pw) < 6:
            error = "Your password needs at least 6 characters."
        elif pw != pw2:
            error = "The two passwords don't match."
        else:
            db = get_db()
            if db.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
                error = "An account with this email already exists. Try logging in."
        if error:
            flash(error, "error")
            return render_template("auth.html", mode="register", email=email)
        first_user = db.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0
        cur = db.execute(
            "INSERT INTO users (email, password_hash, is_admin, created_at) VALUES (?,?,?,?)",
            (email, generate_password_hash(pw), 1 if first_user else 0, _now()))
        db.commit()
        session.clear()
        session["user_id"] = cur.lastrowid
        flash("Welcome! Let's set up your profile so the fit looks right.", "success")
        return redirect(url_for("profile", welcome=1))
    return render_template("auth.html", mode="register")


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user():
        return redirect(url_for("catalogue"))
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        user = get_db().execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        if not user or not check_password_hash(user["password_hash"], request.form.get("password", "")):
            flash("That email and password don't match our records.", "error")
            return render_template("auth.html", mode="login", email=email)
        keep_sel = session.get("selection")
        session.clear()
        session["user_id"] = user["id"]
        if keep_sel:
            session["selection"] = keep_sel
        nxt = request.args.get("next", "")
        if not nxt.startswith("/") or nxt.startswith("//"):
            nxt = url_for("catalogue")
        return redirect(nxt)
    return render_template("auth.html", mode="login")


@app.route("/logout")
def logout():
    session.clear()
    flash("You've been logged out. See you soon!", "info")
    return redirect(url_for("index"))


SIZES_TOP = ["XS", "S", "M", "L", "XL", "XXL"]
SIZES_BOTTOM = ["24", "26", "28", "30", "32", "34", "36", "38", "40"]
SIZES_DRESS = ["XS", "S", "M", "L", "XL"]


@app.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    user = current_user()
    db = get_db()
    p = current_profile()
    if request.method == "POST":
        f = request.form
        errors = []
        name = f.get("full_name", "").strip()
        gender = f.get("gender", "")
        if not name:
            errors.append("Please tell us your name.")
        if gender not in ("female", "male", "nonbinary", "unspecified"):
            errors.append("Please choose a gender option.")

        def num(field, lo, hi, label, cast=float):
            try:
                v = cast(f.get(field, ""))
            except ValueError:
                errors.append(f"Please enter your {label}.")
                return None
            if not lo <= v <= hi:
                errors.append(f"{label.capitalize()} should be between {lo} and {hi}.")
            return v

        age = num("age", 13, 110, "age", int)
        height = num("height_cm", 90, 250, "height (cm)")
        weight = num("weight_kg", 25, 300, "weight (kg)")

        photo_name = p["photo"] if p else None
        upload = request.files.get("photo")
        if upload and upload.filename:
            if not _is_image(upload):
                errors.append("Profile photo must be a JPG, PNG or WEBP image.")
            else:
                remove_file(UPLOADS, photo_name)
                photo_name = save_image(upload, UPLOADS, f"u{user['id']}_profile")
        if f.get("remove_photo") == "1" and not (upload and upload.filename):
            remove_file(UPLOADS, photo_name)
            photo_name = None

        if errors:
            for e in errors:
                flash(e, "error")
            return render_template("profile.html", form=f, sizes_top=SIZES_TOP, sizes_bottom=SIZES_BOTTOM)

        db.execute(
            """INSERT INTO profiles (user_id, full_name, gender, age, height_cm, weight_kg, body_shape,
                   fit_pref, top_size, bottom_size, photo, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(user_id) DO UPDATE SET full_name=excluded.full_name, gender=excluded.gender,
                   age=excluded.age, height_cm=excluded.height_cm, weight_kg=excluded.weight_kg,
                   body_shape=excluded.body_shape, fit_pref=excluded.fit_pref, top_size=excluded.top_size,
                   bottom_size=excluded.bottom_size, photo=excluded.photo, updated_at=excluded.updated_at""",
            (user["id"], name, gender, age, round(height, 1), round(weight, 1),
             f.get("body_shape") or None, f.get("fit_pref") or None,
             f.get("top_size") or None, f.get("bottom_size") or None, photo_name, _now()))
        db.commit()
        flash("Profile saved.", "success")
        if request.args.get("welcome"):
            return redirect(url_for("catalogue"))
        return redirect(url_for("profile"))
    return render_template("profile.html", form=p, sizes_top=SIZES_TOP, sizes_bottom=SIZES_BOTTOM)


@app.route("/profile/delete", methods=["POST"])
@login_required
def delete_account():
    user = current_user()
    db = get_db()
    if not check_password_hash(user["password_hash"], request.form.get("password", "")):
        flash("Password incorrect - your account was not deleted.", "error")
        return redirect(url_for("profile"))
    for prefix_dir in (UPLOADS, RESULTS):
        for name in os.listdir(prefix_dir):
            if name.startswith(f"u{user['id']}_"):
                remove_file(prefix_dir, name)
    db.execute("DELETE FROM users WHERE id = ?", (user["id"],))
    db.commit()
    session.clear()
    flash("Your account and photos have been deleted.", "info")
    return redirect(url_for("index"))


@app.route("/catalogue")
def catalogue():
    db = get_db()
    garments = [garment_dict(r) for r in db.execute("SELECT * FROM garments WHERE active = 1 ORDER BY category DESC, id")]
    favs = []
    user = current_user()
    if user:
        favs = [r[0] for r in db.execute("SELECT garment_id FROM favorites WHERE user_id = ?", (user["id"],))]
    p = current_profile()
    default_for = {"female": "women", "male": "men"}.get(p["gender"] if p else "", "all")
    colors = list({g["color"]: g["color_hex"] for g in garments}.items())
    return render_template("catalogue.html", garments=garments, favorites=favs, colors=colors,
                           default_for=default_for, type_labels=catalogue_seed.TYPE_LABELS)


@app.route("/studio")
@login_required
def studio():
    p = current_profile()
    if not profile_complete(p):
        flash("Please complete your profile first - it helps the model fit garments to you.", "info")
        return redirect(url_for("profile"))
    return render_template("studio.html")


@app.route("/looks")
@login_required
def looks():
    db = get_db()
    rows = db.execute("SELECT * FROM tryons WHERE user_id = ? ORDER BY id DESC", (current_user()["id"],)).fetchall()
    items = []
    for r in rows:
        worn = []
        for cat in CATEGORIES:
            g_row = db.execute("SELECT * FROM garments WHERE id = ?", (r[f"{cat}_id"],)).fetchone()
            if g_row:
                worn.append((garment_dict(g_row), r[f"{cat}_size"]))
        items.append({
            "id": r["id"], "status": r["status"], "message": r["message"],
            "created": datetime.fromisoformat(r["created_at"]).strftime("%d %b %Y, %I:%M %p"),
            "person": url_for("media", kind="uploads", name=r["person_image"]),
            "result": url_for("media", kind="results", name=r["result_image"]) if r["result_image"] else None,
            "garments": worn,
        })
    return render_template("looks.html", looks=items)


@app.route("/looks/<int:tid>/delete", methods=["POST"])
@login_required
def delete_look(tid):
    db = get_db()
    r = db.execute("SELECT * FROM tryons WHERE id = ? AND user_id = ?", (tid, current_user()["id"])).fetchone()
    if not r:
        abort(404)
    p = current_profile()
    if not (p and p["photo"] == r["person_image"]):
        still_used = db.execute("SELECT COUNT(*) FROM tryons WHERE person_image = ? AND id != ?",
                                (r["person_image"], tid)).fetchone()[0]
        if not still_used:
            remove_file(UPLOADS, r["person_image"])
    remove_file(RESULTS, r["result_image"])
    db.execute("DELETE FROM tryons WHERE id = ?", (tid,))
    db.commit()
    flash("Look deleted.", "info")
    return redirect(url_for("looks"))


@app.route("/media/<kind>/<name>")
@login_required
def media(kind, name):
    """Private user images - only the owner can see them."""
    folder = {"uploads": UPLOADS, "results": RESULTS}.get(kind)
    if not folder or not name.startswith(f"u{current_user()['id']}_"):
        abort(404)
    return send_from_directory(folder, name)


# --------------------------------------------------------------------------- #
# Catalogue management (admin = the first account created)
# --------------------------------------------------------------------------- #
@app.route("/admin/garments", methods=["GET", "POST"])
@admin_required
def admin_garments():
    db = get_db()
    if request.method == "POST":
        f = request.form
        img = request.files.get("image")
        errors = []
        if not f.get("name", "").strip():
            errors.append("Garment name is required.")
        if f.get("category") not in CATEGORIES:
            errors.append("Choose Top, Bottom or Dress.")
        if f.get("gender") not in ("women", "men", "unisex"):
            errors.append("Choose who the garment is for.")
        if not img or not img.filename or not _is_image(img):
            errors.append("Upload a JPG, PNG or WEBP garment image (flat-lay on a plain background works best).")
        if errors:
            for e in errors:
                flash(e, "error")
        else:
            name = save_image(img, GARMENT_DIR, "custom")
            try:
                catalogue_seed.make_thumb(os.path.join(GARMENT_DIR, name),
                                          os.path.join(GARMENT_DIR, "thumbs", catalogue_seed.thumb_name(name)))
            except Exception:  # the original is still shown if the thumbnail fails
                app.logger.exception("thumbnail failed")
            sizes = ",".join(s for s in request.form.getlist("sizes"))
            hem = f.get("hem") if f.get("hem") in HEMS else None
            db.execute(
                "INSERT INTO garments (name, category, garment_type, gender, color, color_hex, fabric,"
                " description, sizes, image, created_at, caption, hem) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (f["name"].strip(), f["category"], f.get("garment_type") or "other", f["gender"],
                 f.get("color", "").strip(), f.get("color_hex") or "#cccccc", f.get("fabric", "").strip(),
                 f.get("description", "").strip(), sizes, name, _now(), f.get("caption", "").strip() or None, hem))
            db.commit()
            flash("Garment added to the catalogue.", "success")
            return redirect(url_for("admin_garments"))
    garments = db.execute("SELECT * FROM garments ORDER BY id DESC").fetchall()
    return render_template("admin.html", garments=garments, type_labels=catalogue_seed.TYPE_LABELS,
                           sizes_top=SIZES_TOP, sizes_bottom=SIZES_BOTTOM, sizes_dress=SIZES_DRESS, hems=HEMS)


@app.route("/admin/garments/<int:gid>/toggle", methods=["POST"])
@admin_required
def admin_toggle(gid):
    db = get_db()
    db.execute("UPDATE garments SET active = 1 - active WHERE id = ?", (gid,))
    db.commit()
    return redirect(url_for("admin_garments"))


# --------------------------------------------------------------------------- #
# JSON API used by static/js/app.js
# --------------------------------------------------------------------------- #
@app.route("/api/select", methods=["POST"])
def api_select():
    data = request.get_json(silent=True) or {}
    sel = dict(session.get("selection", {}))
    if data.get("clear"):
        if data["clear"] in CATEGORIES:
            sel.pop(data["clear"], None)
        else:
            sel.clear()
    else:
        g_row = get_garment(data.get("garment_id"))
        if not g_row:
            return jsonify(error="Garment not found."), 404
        slot = g_row["category"]
        if sel.get(slot) == g_row["id"]:
            sel.pop(slot)                       # clicking again un-selects
        else:
            sel[slot] = g_row["id"]
            # a dress replaces top + bottom, and vice versa
            for other in (("top", "bottom") if slot == "dress" else ("dress",)):
                sel.pop(other, None)
    session["selection"] = sel
    return jsonify(selection_payload())


@app.route("/api/favorite", methods=["POST"])
@login_required
def api_favorite():
    gid = (request.get_json(silent=True) or {}).get("garment_id")
    if not get_garment(gid):
        return jsonify(error="Garment not found."), 404
    db = get_db()
    uid = current_user()["id"]
    if db.execute("SELECT 1 FROM favorites WHERE user_id = ? AND garment_id = ?", (uid, gid)).fetchone():
        db.execute("DELETE FROM favorites WHERE user_id = ? AND garment_id = ?", (uid, gid))
        fav = False
    else:
        db.execute("INSERT INTO favorites (user_id, garment_id) VALUES (?,?)", (uid, gid))
        fav = True
    db.commit()
    return jsonify(favorite=fav)


@app.route("/api/tryon", methods=["POST"])
@login_required
def api_tryon():
    user = current_user()
    p = current_profile()
    if not profile_complete(p):
        return jsonify(error="Please complete your profile first."), 400

    sel = session.get("selection", {})
    chosen = {c: get_garment(sel.get(c)) for c in CATEGORIES}
    if chosen["dress"]:
        chosen["top"] = chosen["bottom"] = None
    if not any(chosen.values()):
        return jsonify(error="Pick a top, a bottom or a dress from the catalogue."), 400

    upload = request.files.get("photo")
    if upload and upload.filename:
        if not _is_image(upload):
            return jsonify(error="Your photo must be a JPG, PNG or WEBP image."), 400
        person = save_image(upload, UPLOADS, f"u{user['id']}_person")
        if request.form.get("save_to_profile") == "1":
            db = get_db()
            db.execute("UPDATE profiles SET photo = ? WHERE user_id = ?", (person, user["id"]))
            db.commit()
    elif request.form.get("use_profile_photo") == "1" and p["photo"]:
        person = p["photo"]
    else:
        return jsonify(error="Please upload a photo of yourself."), 400

    garments = []
    for slot in CATEGORIES:
        row = chosen[slot]
        if row:
            garments.append({
                "id": row["id"], "name": row["name"],
                "category": MODEL_CATEGORY[slot],
                "garment_type": row["garment_type"],
                "caption": row["caption"] if "caption" in row.keys() else None,
                "hem": row["hem"] if "hem" in row.keys() else None,
                "image_path": os.path.join(GARMENT_DIR, row["image"]),
                "size": request.form.get(f"{slot}_size") or None,
            })
    body = {k: p[k] for k in ("gender", "age", "height_cm", "weight_kg", "body_shape", "fit_pref")}
    out_name = f"u{user['id']}_result_{uuid.uuid4().hex[:12]}.png"

    try:
        result = tryon_model.run_tryon(os.path.join(UPLOADS, person), garments, body,
                                       os.path.join(RESULTS, out_name))
        if result:
            status, result_image, message = "done", os.path.basename(result), None
        else:
            status, result_image = "awaiting_model", None
            message = "The try-on model isn't connected yet. Your photo and outfit are saved."
    except Exception as exc:  # keep the site alive if the model crashes
        app.logger.exception("try-on failed")
        status, result_image, message = "failed", None, f"The model hit an error: {exc}"

    db = get_db()
    cur = db.execute(
        "INSERT INTO tryons (user_id, person_image, top_id, bottom_id, dress_id, top_size, bottom_size,"
        " dress_size, status, result_image, message, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (user["id"], person, *[chosen[c]["id"] if chosen[c] else None for c in CATEGORIES],
         *[request.form.get(f"{c}_size") if chosen[c] else None for c in CATEGORIES],
         status, result_image, message, _now()))
    db.commit()
    return jsonify(
        id=cur.lastrowid, status=status, message=message,
        person_url=url_for("media", kind="uploads", name=person),
        result_url=url_for("media", kind="results", name=result_image) if result_image else None,
    )


@app.errorhandler(403)
def forbidden(_e):
    return render_template("error.html", code=403, msg="This page is only for the catalogue manager."), 403


@app.errorhandler(404)
def not_found(_e):
    return render_template("error.html", code=404, msg="We couldn't find that page."), 404


@app.errorhandler(413)
def too_large(_e):
    if request.path.startswith("/api/"):
        return jsonify(error="That image is too large (max 12 MB)."), 413
    return render_template("error.html", code=413, msg="That image is too large (max 12 MB)."), 413


init_db()

if __name__ == "__main__":
    app.run(debug=True)
