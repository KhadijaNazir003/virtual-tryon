"""
Caption every garment in the catalogue once (SKU data for the try-on API).

For each image in static/garments/*.png a vision-language model (Qwen2.5-VL-7B-Instruct, Apache-2.0)
returns JSON: caption (our "retain the clothe features. ..." style), target, hem, sleeves, closure.
Runs on Modal (L4); the model weights are cached in a Volume after the first run.

    pip install modal                 # once
    modal run caption_catalogue.py                       # all garments -> captions.json
    modal run caption_catalogue.py --only ds_women_03_jacket.png
    python apply_captions.py                             # writes captions.json into the site's database

Cost: ~2 s per garment on L4 after the model is loaded (~1 min cold start); the whole catalogue is cents.
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).parent
GARMENTS = HERE / "static" / "garments"
OUT = HERE / "captions.json"

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MODELS_DIR = "/models"

app = modal.App("tryon-captioner")
models_vol = modal.Volume.from_name("tryon-captioner-models", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", "transformers==4.51.3", "accelerate",
                 "qwen-vl-utils", "pillow", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": MODELS_DIR})
)

SYSTEM = """You write product data for a virtual try-on system. You see ONE garment product photo (flat-lay or on a hanger).
Answer with a single JSON object and nothing else:
{
  "caption": "retain the clothe features. <one sentence describing ONLY the garment: colour, fabric/texture, neckline or waistband, closure, pockets, sleeves, pattern/embroidery, length>",
  "target": "top" | "dress" | "bottom" | "wide_bottom",
  "hem": "cropped" | "waist" | "hip" | "thigh" | "knee" | "midi" | "ankle",
  "sleeves": "none" | "short" | "three_quarter" | "long",
  "closure": "closed" | "open"
}
Rules: describe the garment only, never a person, background or photo. No opinions or adjectives like beautiful.
ALWAYS end the caption with the garment's length on the body in words, e.g. "ending at the hip", "a flared skirt ending at mid-calf",
"full-length legs to the ankle". Trousers, jeans, palazzo, shalwar and joggers end at the ankle (hem = "ankle"); shorts end at the thigh or knee.
For a dress, say where the skirt ends (knee / mid-calf / ankle). For a top, say whether it ends at the hip, the waist or above (cropped).
hem = where the garment's bottom edge lands on a body: cropped (above the waist), waist, hip (regular top), thigh (long top / kurti / shorts),
knee, midi (mid-calf), ankle (full-length trousers or maxi dress). target: wide_bottom for palazzo/shalwar/wide-leg trousers, bottom for other
trousers/jeans/skirts/shorts, dress for dresses, top for everything worn on the upper body including coats and jackets.
closure = open if the garment is photographed unzipped/unbuttoned showing its lining.
Example caption: "retain the clothe features. A maroon short kurta with white embroidery, a round band collar with a notched placket edged in
white floral embroidery, scattered white leaf motifs, three-quarter sleeves with white embroidered scalloped cuffs, and a straight hip-length hem."
"""


@app.cls(image=image, gpu="L4", volumes={MODELS_DIR: models_vol}, timeout=1800, scaledown_window=120)
class Captioner:
    @modal.enter()
    def load(self):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda")
        self.proc = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=256 * 28 * 28, max_pixels=1024 * 28 * 28)
        models_vol.commit()

    @modal.method()
    def caption(self, name: str, png: bytes) -> dict:
        import io, re
        from PIL import Image
        from qwen_vl_utils import process_vision_info
        img = Image.open(io.BytesIO(png)).convert("RGB")
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Describe this garment as JSON."}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        imgs, vids = process_vision_info(msgs)
        inputs = self.proc(text=[text], images=imgs, videos=vids, padding=True, return_tensors="pt").to("cuda")
        out = self.model.generate(**inputs, max_new_tokens=300, do_sample=False)
        reply = self.proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        m = re.search(r"\{.*\}", reply, re.S)
        try:
            d = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            d = {}
        d.setdefault("caption", reply.strip())
        if not d["caption"].lower().startswith("retain the clothe features"):
            d["caption"] = "retain the clothe features. " + d["caption"].lstrip()
        d["image"] = name
        return d


@app.local_entrypoint()
def main(only: str = ""):
    files = sorted(p for p in GARMENTS.glob("*.png") if not only or p.name == only)
    print(f"captioning {len(files)} garments")
    existing = json.loads(OUT.read_text()) if OUT.exists() and not only else {}
    cap = Captioner()
    results = list(cap.caption.map([p.name for p in files], [p.read_bytes() for p in files]))
    for d in results:
        existing[d["image"]] = d
        print(f"{d['image']}: {d.get('target')} / {d.get('hem')} / {d.get('sleeves')} / {d.get('closure')}\n   {d['caption']}")
    OUT.write_text(json.dumps(existing, indent=2, ensure_ascii=False))
    print(f"wrote {OUT}")