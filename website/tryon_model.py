"""
=====================================================================
  VIRTUAL TRY-ON MODEL  ->  teammate's FLUX Fill + ACE++ ComfyUI workflow
=====================================================================
The heavy model does not run on this PC (it needs a 24 GB NVIDIA GPU).
It runs as an HTTP API: either the Modal deployment in
D:\\fyp\\virtual-tryon\\modal_app.py, or ComfyUI + the same API on any GPU box.

Configure with environment variables (or put them in instance\\tryon.env,
one KEY=value per line):

  TRYON_API_URL   base URL of the API, e.g.
                  https://<workspace>--tryon-comfy-comfyserver-api.modal.run
                  (empty  ->  site runs in "model not connected" mode)
  TRYON_STEPS     sampler steps (default 20; use 8 with TRYON_TURBO=1)
  TRYON_TURBO     1 = FLUX.1-Turbo LoRA on (faster, slightly weaker garment fidelity)
  TRYON_TIMEOUT   seconds to wait for one garment (default 900)

API used:
  tops / dresses : POST /tryon/twopass  (pass 2 only if the old garment shows below the new hem)
  bottoms        : POST /tryon  then poll GET /result/{job_id}
Several garments (top + bottom) are applied one after the other, each on the previous result.
"""
import os
import time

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
STEPS = int(os.environ.get("TRYON_STEPS", "20"))
TURBO = os.environ.get("TRYON_TURBO", "0") == "1"
TIMEOUT = int(os.environ.get("TRYON_TIMEOUT", "900"))

MODEL_READY = bool(API_URL)
MODEL_NAME = "FLUX.1 Fill + ACE++ (ComfyUI)" if MODEL_READY else "Not connected"

# website garment_type -> mask-node target (see REMOVE_LABELS in garment_mask.py)
LONG_TOPS = {"kurti", "coat"}
WIDE_BOTTOMS = {"palazzo", "shalwar"}


def model_status():
    """Shown in the Try-On Studio header."""
    return {"ready": MODEL_READY, "name": MODEL_NAME}


def _target(g):
    t = (g.get("garment_type") or "").lower()
    if g["category"] == "dresses":
        return "dress"
    if g["category"] == "lower_body":
        return "wide_bottom" if t in WIDE_BOTTOMS else "bottom"
    return "long_top" if t in LONG_TOPS else "top"


def _prompt(g, body):
    who = {"women": "A woman", "female": "A woman", "men": "A man", "male": "A man"}.get(
        ((body or {}).get("gender") or "").lower(), "A person")
    return f"retain the clothe features. {who} wearing the {g.get('name', 'garment').lower()}."


def _files(person_bytes, garment_path):
    with open(garment_path, "rb") as f:
        garment_bytes = f.read()
    return {"person": ("person.png", person_bytes, "image/png"),
            "garment": (os.path.basename(garment_path), garment_bytes, "image/png")}


def _one_garment(session, person_bytes, g, body):
    target = _target(g)
    data = {"prompt": _prompt(g, body), "steps": str(STEPS), "target": target}
    files = _files(person_bytes, g["image_path"])

    if target in ("bottom", "wide_bottom"):
        data["turbo"] = "true" if TURBO else "false"
        r = session.post(f"{API_URL}/tryon", data=data, files=files, timeout=120)
        r.raise_for_status()
        job = r.json()["job_id"]
        deadline = time.time() + TIMEOUT
        while time.time() < deadline:
            r = session.get(f"{API_URL}/result/{job}", timeout=60)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image/"):
                return r.content
            if r.status_code >= 400:
                raise RuntimeError(f"try-on failed: {r.text[:300]}")
            time.sleep(2)
        raise TimeoutError(f"try-on still running after {TIMEOUT}s")

    # tops / dresses: one call, server decides on the second pass.
    # Modal answers calls longer than 150 s with a 303 redirect; requests follows it.
    r = session.post(f"{API_URL}/tryon/twopass", data=data, files=files, timeout=TIMEOUT)
    if r.status_code >= 400:
        raise RuntimeError(f"try-on failed ({r.status_code}): {r.text[:300]}")
    return r.content


def run_tryon(person_image_path, garments, body, output_path):
    """
    person_image_path : str   - full path to the user's photo
    garments          : list  - dicts: id, name, garment_type, size, category, image_path (tops first)
    body              : dict  - gender, age, height_cm, weight_kg, body_shape, fit_pref
    output_path       : str   - where to save the final PNG
    Returns output_path, or None if no model is configured. Raises on failure.
    """
    if not MODEL_READY:
        return None
    import requests

    with open(person_image_path, "rb") as f:
        img = f.read()
    with requests.Session() as s:
        for g in garments:
            img = _one_garment(s, img, g, body)
    with open(output_path, "wb") as f:
        f.write(img)
    return output_path
