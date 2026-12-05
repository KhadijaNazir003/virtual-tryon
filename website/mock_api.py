"""
Fake version of the Modal try-on API (same routes and form fields as modal_app.py),
so the website integration can be tested without a GPU.
It pastes the garment next to the person and tints the image instead of running FLUX.

Run (from website/):  .venv\\Scripts\\python mock_api.py      (port 8189)
Then put TRYON_API_URL=http://127.0.0.1:8189 in instance\\tryon.env and restart the website.
"""
import io
import uuid

from flask import Flask, Response, jsonify, request
from PIL import Image, ImageDraw, ImageOps

app = Flask(__name__)
JOBS = {}


def fake_tryon(form, files):
    person = Image.open(files["person"]).convert("RGB")
    garment = Image.open(files["garment"]).convert("RGBA")
    out = ImageOps.colorize(ImageOps.grayscale(person), "#1d2b3a", "#f3e6d8").convert("RGB")
    g = garment.copy(); g.thumbnail((out.width // 3, out.height // 3))
    out.paste(g, (out.width - g.width - 10, 10), g)
    ImageDraw.Draw(out).text((10, 10), f"MOCK target={form.get('target')} steps={form.get('steps')}", fill="red")
    buf = io.BytesIO(); out.save(buf, format="PNG")
    return buf.getvalue()


@app.post("/tryon")
def tryon():
    job = uuid.uuid4().hex
    JOBS[job] = fake_tryon(request.form, request.files)
    return jsonify(job_id=job, seed=0, status="queued", result_url=f"/result/{job}")


@app.get("/result/<job>")
def result(job):
    if job not in JOBS:
        return jsonify(detail="unknown job id"), 500
    return Response(JOBS[job], mimetype="image/png")


@app.post("/tryon/twopass")
def twopass():
    if not request.form.get("prompt"):
        return jsonify(detail="prompt is required"), 422
    return Response(fake_tryon(request.form, request.files), mimetype="image/png", headers={"X-Two-Pass": "False"})


@app.get("/health")
def health():
    return jsonify(ok=True, missing_nodes=[], mock=True)


if __name__ == "__main__":
    app.run(port=8189)
