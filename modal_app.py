"""
Run the "Put on any clothe V3" ComfyUI workflow on Modal as an API.

Files next to this one: workflow.json (your API-format workflow)

One-time:
    pip install modal
    modal setup
    modal secret create huggingface HF_TOKEN=hf_xxx      # accept FLUX.1-Fill-dev licence on HF first
    modal run modal_app.py::download_models              # ~20 GB into a Volume, CPU only, runs once

Deploy / test:
    modal serve modal_app.py     # dev: live URL, stops when you Ctrl+C
    modal deploy modal_app.py    # permanent URL
"""

import asyncio
import io
import json
import os
import subprocess
import time
import uuid
from copy import deepcopy
from pathlib import Path

import modal

APP_NAME = "tryon-comfy"
GPU = ["L4", "A10G", "L40S", "A100", "H100"]   # first available wins; all >= 24 GB
COMFY_DIR = "/root/comfy/ComfyUI"
MODELS_DIR = "/models"         # Volume mount
COMFY_PORT = 8188

app = modal.App(APP_NAME)
models_vol = modal.Volume.from_name("tryon-comfy-models", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface")

# (url, ComfyUI models subfolder, filename the workflow expects)
MODELS = [
    ("https://huggingface.co/mp3pintyo/FLUX.1/resolve/main/flux1-fill-dev.safetensors", "unet", "flux1-fill-dev.safetensors"),
    ("https://huggingface.co/zer0int/CLIP-GmP-ViT-L-14/resolve/main/ViT-L-14-GmP-ft.safetensors", "clip", "CLIP-GmP-ViT-L-14.safetensors"),
    ("https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp16.safetensors", "clip", "t5xxl_fp16.safetensors"),
    ("https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors", "vae", "ae.safetensors"),
    ("https://huggingface.co/camenduru/FLUX.1-dev/resolve/fc63f3204a12362f98c04bc4c981a06eb9123eee/FLUX.1-Turbo-Alpha.safetensors", "loras", "FLUX.1-Turbo-Alpha.safetensors"),
    ("https://huggingface.co/ali-vilab/ACE_Plus/resolve/main/ace_plus_fft.safetensors", "loras", "ace_plus_fft.safetensors"),
]

# Custom node repos, cloned into ComfyUI/custom_nodes at image build.
# ComfyUI_Patches_ll provides FluxForwardOverrider / ApplyTeaCachePatch (nodes 134/135).
CUSTOM_NODE_REPOS = [
    "https://github.com/kijai/ComfyUI-KJNodes",
    "https://github.com/rgthree/rgthree-comfy",
    "https://github.com/lldacing/ComfyUI_Patches_ll",
    # GGUF / smZNodes / rcsaquino removed: not used by the workflow (rcsaquino needs rembg and never imported)
]

CLONE_NODES_CMD = " && ".join(
    f"cd {COMFY_DIR}/custom_nodes && git clone --depth 1 {repo} && "
    f"(test -f {repo.rstrip('/').split('/')[-1]}/requirements.txt && "
    f"pip install -r {repo.rstrip('/').split('/')[-1]}/requirements.txt || true)"
    for repo in CUSTOM_NODE_REPOS
)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libegl1", "libgles2", "libglib2.0-0", "libsm6", "libxext6", "libxrender1", "libgomp1")
    .pip_install("comfy-cli", "fastapi[standard]", "httpx", "pillow", "huggingface_hub[hf_transfer]", "python-multipart", "transformers", "mediapipe", "opencv-python-headless")
    .run_commands("comfy --skip-prompt install --fast-deps --nvidia")
    .run_commands(CLONE_NODES_CMD)
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .env({"CLOTHES_SEG_MODEL": f"{MODELS_DIR}/segformer_b2_clothes"})
    .add_local_file(Path(__file__).parent / "clothes_mask_node.py", f"{COMFY_DIR}/custom_nodes/tryon_clothes_mask/__init__.py")
    .add_local_file(Path(__file__).parent / "garment_mask.py", f"{COMFY_DIR}/custom_nodes/tryon_clothes_mask/garment_mask.py")
    .add_local_file(Path(__file__).parent / "pose_landmarker.task", f"{COMFY_DIR}/custom_nodes/tryon_clothes_mask/pose_landmarker.task")
    .add_local_file(Path(__file__).parent / "workflow.json", "/root/workflow.json")
)


# ---------- one-time model download (CPU container, cheap) ----------

@app.function(image=image, volumes={MODELS_DIR: models_vol}, secrets=[hf_secret], timeout=3600)
def download_models():
    import httpx

    for url, sub, target in MODELS:
        dest = Path(MODELS_DIR) / sub / target
        if dest.exists():
            print(f"skip  {target} (already in volume)")
            continue
        if not url:
            print(f"SKIP  {target}: no url set")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        headers = {}
        if "huggingface.co" in url and os.environ.get("HF_TOKEN"):
            headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
        if "civitai.com" in url and os.environ.get("CIVITAI_TOKEN"):
            url += ("&" if "?" in url else "?") + f"token={os.environ['CIVITAI_TOKEN']}"
        print(f"get   {target}  <-  {url}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=None) as r:
            if r.status_code != 200:
                raise RuntimeError(f"{target}: HTTP {r.status_code} from {url}")
            done = 0
            with open(tmp, "wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if done % (500 << 20) < (1 << 20):
                        print(f"      {target}: {done / (1 << 30):.1f} GB")
        tmp.rename(dest)
        models_vol.commit()
        print(f"ok    {target}")

    seg_dir = Path(MODELS_DIR) / "segformer_b2_clothes"
    if not (seg_dir / "config.json").exists():
        from huggingface_hub import snapshot_download
        print("get   segformer_b2_clothes (auto-mask model)")
        snapshot_download("mattmdjaga/segformer_b2_clothes", local_dir=str(seg_dir),
                          allow_patterns=["*.json", "*.safetensors"])
        models_vol.commit()
        print("ok    segformer_b2_clothes")
    print("done")


# ---------- workflow preparation ----------

NODE_PERSON, NODE_GARMENT, NODE_PROMPT, NODE_SAMPLER, NODE_SAVE, NODE_SEG = "78", "77", "70", "74", "94", "200"


def load_workflow() -> dict:
    wf = json.loads(Path("/root/workflow.json").read_text())
    # Drop TeaCache nodes unless their pack is installed; wire LoRA loader straight into DifferentialDiffusion
    if "135" in wf and not any("Patches_ll" in r for r in CUSTOM_NODE_REPOS):
        wf["75"]["inputs"]["model"] = ["88", 0]
        wf.pop("134", None)
        wf.pop("135", None)
    # Auto clothing mask: person image -> segformer -> Grow Mask With Blur (node 80)
    wf[NODE_SEG] = {
        "inputs": {"image": [NODE_PERSON, 0], "garment": [NODE_GARMENT, 0], "target": "top"},
        "class_type": "TryOnMask",
        "_meta": {"title": "Try-On Mask (auto)"},
    }
    # Our node already grows + feathers the mask, so bypass Grow Mask With Blur (node 80):
    # feed the mask straight into Convert Mask to Image (node 85). Node 80 is left in place
    # (unused) so a manual-mask request can re-point to it.
    wf["85"]["inputs"]["mask"] = [NODE_SEG, 0]
    # UI-only previews
    for nid in ("83", "92", "93"):
        wf.pop(nid, None)
    return wf


# ---------- Interactive ComfyUI GUI (for painting masks / editing the graph) ----------
#   modal serve modal_app.py  ->  open the ComfyServerUI URL in your browser

def _link_models():
    for _, sub, target in MODELS:
        link = Path(COMFY_DIR) / "models" / sub / target
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(Path(MODELS_DIR) / sub / target)


@app.function(
    image=image,
    gpu=GPU,
    memory=32768,
    volumes={MODELS_DIR: models_vol},
    scaledown_window=300,     # GUI stays up 5 min after your last click
    timeout=3600,
    max_containers=1,
)
@modal.concurrent(max_inputs=10)
@modal.web_server(COMFY_PORT, startup_timeout=180)
def ui():
    _link_models()
    # drop the workflow into the UI's default folder so it appears under Workflows
    wf_dir = Path(COMFY_DIR) / "user" / "default" / "workflows"
    wf_dir.mkdir(parents=True, exist_ok=True)
    (wf_dir / "tryon.json").write_text(Path("/root/workflow.json").read_text())
    subprocess.Popen(
        f"comfy launch -- --listen 0.0.0.0 --port {COMFY_PORT} --disable-auto-launch",
        shell=True,
    )


# ---------- GPU container: headless ComfyUI + FastAPI ----------

@app.cls(
    image=image,
    gpu=GPU,
    memory=32768,
    volumes={MODELS_DIR: models_vol},
    scaledown_window=180,     # keep the container (and its job history) 3 min after the last request
    timeout=900,
)
@modal.concurrent(max_inputs=4)
class ComfyServer:
    @modal.enter()
    def start(self):
        _link_models()

        subprocess.Popen(
            f"comfy launch -- --listen 127.0.0.1 --port {COMFY_PORT} --disable-auto-launch",
            shell=True,
        )
        import httpx
        for _ in range(120):
            try:
                if httpx.get(f"http://127.0.0.1:{COMFY_PORT}/system_stats", timeout=2).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(1)
        raise RuntimeError("ComfyUI did not start")

    @modal.asgi_app()
    def api(self):
        import httpx
        from fastapi import FastAPI, File, Form, HTTPException, UploadFile
        from fastapi.responses import Response, JSONResponse
        from PIL import Image

        base = f"http://127.0.0.1:{COMFY_PORT}"
        workflow = load_workflow()
        web = FastAPI(title="Virtual try-on (Modal)")

        def merge_mask_into_alpha(person_bytes: bytes, mask_bytes: bytes) -> bytes:
            person = Image.open(io.BytesIO(person_bytes)).convert("RGB")
            mask = Image.open(io.BytesIO(mask_bytes)).convert("L").resize(person.size)
            person.putalpha(Image.eval(mask, lambda v: 255 - v))  # white in mask -> transparent -> repainted
            buf = io.BytesIO()
            person.save(buf, format="PNG")
            return buf.getvalue()

        async def upload(client, data: bytes, name: str) -> str:
            r = await client.post(f"{base}/upload/image", files={"image": (name, data, "image/png")}, data={"overwrite": "true"})
            r.raise_for_status()
            return r.json()["name"]

        @web.get("/health")
        async def health():
            async with httpx.AsyncClient(timeout=10) as client:
                info = (await client.get(f"{base}/object_info")).json()
            missing = sorted({n["class_type"] for n in workflow.values()} - set(info))
            return {"ok": not missing, "missing_nodes": missing}

        @web.post("/tryon")
        async def tryon(
            person: UploadFile = File(...),
            mask: UploadFile | None = File(None, description="Optional manual B/W mask; omitted = auto-segment"),
            garment: UploadFile = File(...),
            prompt: str = Form("retain the clothe features. A person wearing the garment."),
            seed: int | None = Form(None),
            steps: int = Form(20),
            target: str = Form("top", description="top | long_top | dress | bottom | wide_bottom"),
            guidance: float = Form(40.0),
            turbo: bool = Form(False, description="enable the FLUX.1-Turbo LoRA (faster, weaker reference fidelity)"),
            fill_below_hem: bool = Form(False, description="single-pass: repaint old garment below the new hem too (prefer /tryon/twopass)"),
        ):
            job = uuid.uuid4().hex[:8]
            person_bytes = await person.read()
            person_png = merge_mask_into_alpha(person_bytes, await mask.read()) if mask else person_bytes
            garment_bytes = await garment.read()

            async with httpx.AsyncClient(timeout=60) as client:
                wf = deepcopy(workflow)
                wf[NODE_PERSON]["inputs"]["image"] = await upload(client, person_png, f"{job}_person.png")
                wf[NODE_GARMENT]["inputs"]["image"] = await upload(client, garment_bytes, f"{job}_garment.png")
                if fill_below_hem and not mask:
                    prompt = prompt.rstrip() + " Below the garment's hem, the trousers already being worn continue naturally; bare forearms below the sleeves."
                wf[NODE_PROMPT]["inputs"]["text"] = prompt
                # Deterministic by default: same person + garment + prompt -> same seed -> same image.
                if seed is None:
                    import hashlib
                    h = hashlib.sha256(person_bytes + garment_bytes + prompt.encode()).digest()
                    seed = int.from_bytes(h[:6], "big")
                wf[NODE_SAMPLER]["inputs"]["seed"] = seed
                wf[NODE_SAMPLER]["inputs"]["steps"] = steps
                wf["71"]["inputs"]["guidance"] = guidance
                wf["88"]["inputs"]["lora_1"]["on"] = bool(turbo)
                if mask:   # manual mask supplied -> use alpha from the uploaded image instead of segformer
                    wf["80"]["inputs"]["mask"] = [NODE_PERSON, 1]   # painted alpha -> grow/blur -> concat
                    wf["85"]["inputs"]["mask"] = ["80", 0]
                    wf.pop(NODE_SEG, None)
                else:
                    wf[NODE_SEG]["inputs"]["target"] = target
                    wf[NODE_SEG]["inputs"]["fill_below_hem"] = bool(fill_below_hem)
                wf[NODE_SAVE]["inputs"]["filename_prefix"] = f"tryon_{job}"

                r = await client.post(f"{base}/prompt", json={"prompt": wf, "client_id": job})
                if r.status_code != 200:
                    raise HTTPException(400, f"ComfyUI rejected workflow: {r.text}")
                prompt_id = r.json()["prompt_id"]

            # Return immediately; the client polls /result/{prompt_id}.
            return JSONResponse({"job_id": prompt_id, "seed": seed, "status": "queued",
                                 "result_url": f"/result/{prompt_id}"})

        async def _fetch_result(prompt_id: str):
            """-> ('pending'|'running'|'done'|'error', payload)"""
            async with httpx.AsyncClient(timeout=30) as client:
                hist = (await client.get(f"{base}/history/{prompt_id}")).json()
                if prompt_id not in hist:
                    q = (await client.get(f"{base}/queue")).json()
                    running = any(item[1] == prompt_id for item in q.get("queue_running", []))
                    pending = any(item[1] == prompt_id for item in q.get("queue_pending", []))
                    if running:
                        return "running", None
                    if pending:
                        return "pending", None
                    return "error", "unknown job id (expired or never submitted to this container)"
                entry = hist[prompt_id]
                if entry.get("status", {}).get("status_str") == "error":
                    msgs = entry["status"].get("messages", [])
                    err = next((m[1] for m in msgs if m[0] == "execution_error"), {})
                    return "error", f"{err.get('node_type')}: {err.get('exception_message', 'workflow failed')}"
                images = entry["outputs"].get(NODE_SAVE, {}).get("images", [])
                if not images:
                    return "error", "no output image produced"
                info = images[0]
                out = await client.get(f"{base}/view", params={"filename": info["filename"],
                                                               "subfolder": info.get("subfolder", ""), "type": info["type"]})
                out.raise_for_status()
                return "done", out.content

        @web.get("/status/{prompt_id}")
        async def status(prompt_id: str):
            state, payload = await _fetch_result(prompt_id)
            return {"job_id": prompt_id, "status": state, "error": payload if state == "error" else None}

        @web.get("/result/{prompt_id}")
        async def result(prompt_id: str):
            state, payload = await _fetch_result(prompt_id)
            if state == "done":
                return Response(content=payload, media_type="image/png", headers={"X-Prompt-Id": prompt_id})
            if state == "error":
                raise HTTPException(500, payload)
            return JSONResponse({"job_id": prompt_id, "status": state}, status_code=202)

        async def _stats(client, tag):
            try:
                r = await client.get(f"{base}/view", params={"filename": f"{tag}_stats.json", "subfolder": "", "type": "output"})
                return r.json() if r.status_code == 200 else {}
            except Exception:
                return {}

        def _stats_headers(prefix, s):
            return {f"X-{prefix}-Pose": str(s.get("pose")), f"X-{prefix}-Turn": f"{s.get('turn', -1):.2f}",
                    f"X-{prefix}-Mask": f"{s.get('mask', -1):.3f}", f"X-{prefix}-OldBelowHem": f"{s.get('old_below_hem', -1):.3f}"}

        @web.get("/output/{prefix}")
        async def output_by_prefix(prefix: str):
            """Fetch the most recent ComfyUI output image whose filename starts with prefix (e.g. tryon_<job>_p1)."""
            import glob
            files = sorted(glob.glob(f"{COMFY_DIR}/output/{prefix}*.png"), key=os.path.getmtime)
            if not files:
                raise HTTPException(404, f"no output starting with {prefix}")
            return Response(content=Path(files[-1]).read_bytes(), media_type="image/png")

        @web.post("/mask")
        async def mask_preview(
            person: UploadFile = File(...),
            garment: UploadFile = File(...),
            target: str = Form("top"),
        ):
            """Run only the mask node on the server and return the debug overlay (red = repaint, blue = protected)."""
            job = uuid.uuid4().hex[:8]
            async with httpx.AsyncClient(timeout=120) as client:
                p = await upload(client, await person.read(), f"{job}_person.png")
                g = await upload(client, await garment.read(), f"{job}_garment.png")
                wf = {
                    "1": {"inputs": {"image": p}, "class_type": "LoadImage"},
                    "2": {"inputs": {"image": g}, "class_type": "LoadImage"},
                    "3": {"inputs": {"image": ["1", 0], "garment": ["2", 0], "target": target, "fill_below_hem": False,
                                     "stats_tag": f"maskdbg_{job}"}, "class_type": "TryOnMask"},
                    "4": {"inputs": {"images": ["3", 1], "filename_prefix": f"maskdbg_{job}"}, "class_type": "SaveImage"},
                }
                r = await client.post(f"{base}/prompt", json={"prompt": wf, "client_id": job})
                if r.status_code != 200:
                    raise HTTPException(400, r.text)
                pid = r.json()["prompt_id"]
                for _ in range(120):
                    hist = (await client.get(f"{base}/history/{pid}")).json()
                    if pid in hist:
                        break
                    await asyncio.sleep(1)
                else:
                    raise HTTPException(504, "mask node timed out")
                entry = hist[pid]
                if entry.get("status", {}).get("status_str") == "error":
                    msgs = entry["status"].get("messages", [])
                    err = next((m[1] for m in msgs if m[0] == "execution_error"), {})
                    raise HTTPException(500, f"{err.get('node_type')}: {err.get('exception_message')}")
                info = entry["outputs"]["4"]["images"][0]
                out = await client.get(f"{base}/view", params={"filename": info["filename"],
                                                               "subfolder": info.get("subfolder", ""), "type": info["type"]})
                st = await _stats(client, f"maskdbg_{job}")
            return Response(content=out.content, media_type="image/png", headers=_stats_headers("Mask", st))

        async def _run_pass(client, wf, job):
            r = await client.post(f"{base}/prompt", json={"prompt": wf, "client_id": job})
            if r.status_code != 200:
                raise HTTPException(400, f"ComfyUI rejected workflow: {r.text}")
            pid = r.json()["prompt_id"]
            for _ in range(900):
                state, payload = await _fetch_result(pid)
                if state == "done":
                    return payload
                if state == "error":
                    raise HTTPException(500, payload)
                await asyncio.sleep(1)
            raise HTTPException(504, "pass timed out")

        @web.post("/tryon/twopass")
        @web.post("/tryon/auto")
        async def tryon_twopass(
            person: UploadFile = File(...),
            garment: UploadFile = File(...),
            prompt: str = Form(...),
            seed: int | None = Form(None),
            steps: int = Form(20),
            target: str = Form("top"),
            guidance: float = Form(40.0),
            lower_prompt: str = Form("plain loose trousers from the waist down to the ankle, same fabric and colour as the trousers visible at the bottom; no tunic, no kurta, no overgarment; bare forearms"),
            return_pass1: bool = Form(False, description="return pass-1 | final side by side (debug)"),
            auto: str = Form("auto", description="auto = run pass 2 only if old garment remains below the new hem; always; never"),
            min_below_hem: float = Form(0.01, description="fraction of image of old garment below hem that triggers pass 2"),
        ):
            """One call for any top/dress. Pass 1 = new garment. Pass 2 (only when needed, decided from the
            mask stats) = repaint old garment left below the new hem as the existing lower clothing.
            pass 1 = new garment, mask stops at its own hem;
            pass 2 = repaint only the old garment below that hem as the existing lower clothing."""
            job = uuid.uuid4().hex[:8]
            person_bytes = await person.read(); garment_bytes = await garment.read()
            if seed is None:
                import hashlib
                seed = int.from_bytes(hashlib.sha256(person_bytes + garment_bytes + prompt.encode()).digest()[:6], "big")
            async with httpx.AsyncClient(timeout=120) as client:
                p_name = await upload(client, person_bytes, f"{job}_person.png")
                g_name = await upload(client, garment_bytes, f"{job}_garment.png")

                # ---- pass 1: garment only, no fill below hem
                wf = deepcopy(workflow)
                wf[NODE_PERSON]["inputs"]["image"] = p_name
                wf[NODE_GARMENT]["inputs"]["image"] = g_name
                wf[NODE_PROMPT]["inputs"]["text"] = prompt
                wf[NODE_SAMPLER]["inputs"]["seed"] = seed
                wf[NODE_SAMPLER]["inputs"]["steps"] = steps
                wf["71"]["inputs"]["guidance"] = guidance
                wf["88"]["inputs"]["lora_1"]["on"] = False
                wf[NODE_SEG]["inputs"]["target"] = target
                wf[NODE_SEG]["inputs"]["fill_below_hem"] = False
                wf[NODE_SEG]["inputs"]["mode"] = "garment"
                wf[NODE_SEG]["inputs"]["stats_tag"] = f"tryon_{job}_p1"
                wf[NODE_SAVE]["inputs"]["filename_prefix"] = f"tryon_{job}_p1"
                img1 = await _run_pass(client, wf, job + "a")
                st1 = await _stats(client, f"tryon_{job}_p1")

                # ---- decide: is there old garment left below the new hem? (node reports the fraction)
                need_pass2 = (auto == "auto" and st1.get("old_below_hem", 0.0) > min_below_hem) or auto == "always"
                if not need_pass2:
                    hdr = {"X-Seed": str(seed), "X-Two-Pass": "False"}
                    hdr.update(_stats_headers("P1", st1))
                    return Response(content=img1, media_type="image/png", headers=hdr)

                # ---- pass 2: lower body, mask = old garment below the new hem, computed on the ORIGINAL photo
                # (the pass-1 image no longer has the old garment labels where the new one is, but below the hem
                #  the old garment is untouched, so segmentation on the original is what we want)
                p1_name = await upload(client, img1, f"{job}_pass1.png")
                wf2 = deepcopy(workflow)
                wf2[NODE_PERSON]["inputs"]["image"] = p1_name            # pixels to repaint from
                # pass 2 must NOT see the garment as a reference (ACE++ would copy it into the hole), but the
                # mask node still needs it for the hem position -> blank image for the canvas, real garment for the mask
                blank = io.BytesIO(); Image.new("RGB", (768, 1024), (245, 245, 245)).save(blank, format="PNG")
                blank_name = await upload(client, blank.getvalue(), f"{job}_blank.png")
                wf2[NODE_GARMENT]["inputs"]["image"] = blank_name
                wf2["202"] = {"inputs": {"image": g_name}, "class_type": "LoadImage", "_meta": {"title": "Garment (mask only)"}}
                wf2[NODE_SEG]["inputs"]["garment"] = ["202", 0]
                # mask node reads the ORIGINAL person for segmentation/pose:
                wf2["201"] = {"inputs": {"image": p_name}, "class_type": "LoadImage", "_meta": {"title": "Original person"}}
                wf2[NODE_SEG]["inputs"]["image"] = ["201", 0]
                wf2[NODE_SEG]["inputs"]["target"] = target
                wf2[NODE_SEG]["inputs"]["mode"] = "below_hem"
                wf2[NODE_SEG]["inputs"]["stats_tag"] = f"tryon_{job}_p2"
                wf2[NODE_PROMPT]["inputs"]["text"] = "retain the clothe features. " + lower_prompt
                wf2[NODE_SAMPLER]["inputs"]["seed"] = seed
                wf2[NODE_SAMPLER]["inputs"]["steps"] = steps
                wf2["71"]["inputs"]["guidance"] = guidance
                wf2["88"]["inputs"]["lora_1"]["on"] = False
                wf2[NODE_SAVE]["inputs"]["filename_prefix"] = f"tryon_{job}_p2"
                img2 = await _run_pass(client, wf2, job + "b")
                st2 = await _stats(client, f"tryon_{job}_p2")
            hdr = {"X-Seed": str(seed), "X-Pass1": f"tryon_{job}_p1", "X-Two-Pass": "True"}
            hdr.update(_stats_headers("P1", st1)); hdr.update(_stats_headers("P2", st2))
            if return_pass1:
                # side-by-side: pass-1 | final, so both can be inspected from one response
                a = Image.open(io.BytesIO(img1)).convert("RGB"); b = Image.open(io.BytesIO(img2)).convert("RGB")
                h = max(a.height, b.height)
                sheet = Image.new("RGB", (a.width + b.width + 16, h), (255, 255, 255))
                sheet.paste(a, (0, 0)); sheet.paste(b, (a.width + 16, 0))
                buf = io.BytesIO(); sheet.save(buf, format="PNG")
                return Response(content=buf.getvalue(), media_type="image/png", headers=hdr)
            return Response(content=img2, media_type="image/png", headers=hdr)

        @web.post("/tryon/sync")
        async def tryon_sync(
            person: UploadFile = File(...),
            garment: UploadFile = File(...),
            mask: UploadFile | None = File(None),
            prompt: str = Form("retain the clothe features. A person wearing the garment."),
            seed: int | None = Form(None),
            steps: int = Form(20),
            target: str = Form("top"),
            guidance: float = Form(40.0),
            turbo: bool = Form(False),
            fill_below_hem: bool = Form(False),
            max_wait: int = Form(600),
        ):
            """Convenience: submit and wait (for curl). Prefer /tryon + /result for apps."""
            sub = await tryon(person=person, mask=mask, garment=garment, prompt=prompt, seed=seed, steps=steps,
                              target=target, guidance=guidance, turbo=turbo, fill_below_hem=fill_below_hem)
            pid = json.loads(sub.body)["job_id"]
            for _ in range(max_wait):
                state, payload = await _fetch_result(pid)
                if state == "done":
                    return Response(content=payload, media_type="image/png", headers={"X-Prompt-Id": pid})
                if state == "error":
                    raise HTTPException(500, payload)
                await asyncio.sleep(1)
            raise HTTPException(504, f"still {state} after {max_wait}s; poll /result/{pid}")

        return web