"""
=====================================================================
  VIRTUAL TRY-ON MODEL  ->  FLUX Fill + ACE++ ComfyUI workflow (../modal_app.py)
=====================================================================
The model runs as an HTTP API on Modal. One call per try-on:

  POST /tryon/outfit   top and/or bottom (a dress goes as the top with top_target=dress)
                       top    -> top pass, then old garment below the hem is repainted
                       bottom -> one pass, nothing above the existing top's hem is touched
                       both   -> top, old-garment removal, then the bottom on that image

Per-garment data comes from the catalogue (SKU data), never from the person:
  caption  "retain the clothe features. A ..."   (garments.caption, made by caption_catalogue.py)
  hem      cropped | waist | hip | thigh | knee | midi | ankle   (garments.hem)
  target   from category + garment_type (see _target)

Configure with environment variables (or instance\\tryon.env, one KEY=value per line):
  TRYON_API_URL   e.g. https://<workspace>--tryon-comfy-comfyserver-api.modal.run  (empty -> "not connected")
  TRYON_TIMEOUT   seconds to wait for the whole outfit (default 900)
  TRYON_STEPS / TRYON_TURBO / TRYON_GUIDANCE   optional overrides; unset = the API's defaults (12 / on / 30)
"""
import os

BASE = os.path.dirname(os.path.abspath(__file__))


def _load_env_file():
    path = os.path.join(BASE, "instance", "tryon.env")
    if os.path.isfile(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


_load_env_file()

API_URL = os.environ.get("TRYON_API_URL", "").rstrip("/")
TIMEOUT = int(os.environ.get("TRYON_TIMEOUT", "900"))

MODEL_READY = bool(API_URL)
MODEL_NAME = "FLUX.1 Fill + ACE++ (ComfyUI)" if MODEL_READY else "Not connected"

# website garment_type -> mask-node target (REMOVE_LABELS in garment_mask.py)
WIDE_BOTTOMS = {"palazzo", "shalwar", "balloon", "wideleg", "skirt"}
# fallback hem by garment_type when the catalogue row has no hem yet
DEFAULT_HEM = {
    "tshirt": "hip", "longsleeve": "hip", "shirt": "hip", "blouse": "hip", "polo": "hip",
    "hoodie": "hip", "sweater": "hip", "jacket": "hip", "puffer": "hip",
    "kurti": "thigh", "coat": "knee",
    "jeans": "ankle", "trousers": "ankle", "palazzo": "ankle", "shalwar": "ankle", "joggers": "ankle",
    "shorts": "thigh", "skirt": "knee", "dress": "midi",
}


def model_status():
    """Shown in the Try-On Studio header."""
    return {"ready": MODEL_READY, "name": MODEL_NAME}


def _target(g):
    t = (g.get("garment_type") or "").lower()
    if g["category"] == "dresses":
        return "dress"
    if g["category"] == "lower_body":
        return "wide_bottom" if t in WIDE_BOTTOMS else "bottom"
    return "top"


def _caption(g):
    """SKU caption; falls back to the catalogue description so the API always gets garment-only text."""
    c = (g.get("caption") or "").strip()
    if not c:
        c = (g.get("description") or g.get("name") or "the garment").strip().rstrip(".")
        c = f"retain the clothe features. {c}."
    elif not c.lower().startswith("retain the clothe features"):
        c = "retain the clothe features. " + c
    return c


def _hem(g):
    return (g.get("hem") or DEFAULT_HEM.get((g.get("garment_type") or "").lower()) or "auto")


def run_tryon(person_image_path, garments, body, output_path):
    """
    person_image_path : str   - full path to the user's photo
    garments          : list  - dicts: id, name, garment_type, size, category, image_path, caption, hem
    body              : dict  - profile fields (not sent to the model; kept for the signature)
    output_path       : str   - where to save the final PNG
    Returns output_path, or None if no model is configured. Raises on failure.
    """
    if not MODEL_READY:
        return None
    import requests

    top = next((g for g in garments if g["category"] in ("upper_body", "dresses")), None)
    bottom = next((g for g in garments if g["category"] == "lower_body"), None)
    if top is None and bottom is None:
        raise ValueError("no garment to try on")

    with open(person_image_path, "rb") as f:
        files = {"person": ("person.png", f.read(), "image/png")}
    data = {}
    if top:
        with open(top["image_path"], "rb") as f:
            files["top"] = (os.path.basename(top["image_path"]), f.read(), "image/png")
        data.update(top_prompt=_caption(top), top_target=_target(top), top_hem=_hem(top))
    if bottom:
        with open(bottom["image_path"], "rb") as f:
            files["bottom"] = (os.path.basename(bottom["image_path"]), f.read(), "image/png")
        data.update(bottom_prompt=_caption(bottom), bottom_target=_target(bottom))
    for env, key in (("TRYON_STEPS", "steps"), ("TRYON_GUIDANCE", "guidance")):
        if os.environ.get(env):
            data[key] = os.environ[env]
    if os.environ.get("TRYON_TURBO") in ("0", "1"):
        data["turbo"] = "true" if os.environ["TRYON_TURBO"] == "1" else "false"

    # Modal answers calls longer than 150 s with a 303 redirect; requests follows it.
    r = requests.post(f"{API_URL}/tryon/outfit", data=data, files=files, timeout=TIMEOUT)
    if r.status_code >= 400 or not r.headers.get("content-type", "").startswith("image/"):
        raise RuntimeError(f"try-on failed ({r.status_code}): {r.text[:300]}")
    with open(output_path, "wb") as f:
        f.write(r.content)
    return output_path
