"""
ComfyUI custom node: SegformerClothesMask
Input:  IMAGE (person photo), categories (comma-separated)
Output: MASK (1 = clothing region to replace)

Uses mattmdjaga/segformer_b2_clothes (ATR labels).
Model path comes from the CLOTHES_SEG_MODEL env var, else downloaded from HF.
"""

import os
import torch
import torch.nn.functional as F

LABELS = {
    "Background": 0, "Hat": 1, "Hair": 2, "Sunglasses": 3, "Upper-clothes": 4,
    "Skirt": 5, "Pants": 6, "Dress": 7, "Belt": 8, "Left-shoe": 9, "Right-shoe": 10,
    "Face": 11, "Left-leg": 12, "Right-leg": 13, "Left-arm": 14, "Right-arm": 15,
    "Bag": 16, "Scarf": 17,
}

_model = None
_processor = None


def _load():
    global _model, _processor
    if _model is None:
        from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor
        src = os.environ.get("CLOTHES_SEG_MODEL", "")
        if not (src and os.path.isfile(os.path.join(src, "config.json"))):
            print(f"[tryon] local segformer not found at {src!r}; downloading from HF hub")
            src = "mattmdjaga/segformer_b2_clothes"
        _processor = SegformerImageProcessor.from_pretrained(src)
        _model = AutoModelForSemanticSegmentation.from_pretrained(src).eval()
        if torch.cuda.is_available():
            _model = _model.cuda()
    return _model, _processor


class SegformerClothesMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "categories": ("STRING", {"default": "Upper-clothes,Dress", "multiline": False}),
            }
        }

    RETURN_TYPES = ("MASK",)
    FUNCTION = "run"
    CATEGORY = "tryon"

    def run(self, image, categories):
        model, processor = _load()
        wanted = [LABELS[c.strip()] for c in categories.split(",") if c.strip() in LABELS]
        masks = []
        for img in image:  # img: H,W,C float 0-1
            pil = torch.clamp(img * 255, 0, 255).byte().cpu().numpy()
            inputs = processor(images=pil, return_tensors="pt")
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = model(**inputs).logits
            logits = F.interpolate(logits, size=img.shape[:2], mode="bilinear", align_corners=False)
            seg = logits.argmax(dim=1)[0].cpu()
            m = torch.zeros_like(seg, dtype=torch.float32)
            for idx in wanted:
                m[seg == idx] = 1.0
            masks.append(m)
        return (torch.stack(masks),)


NODE_CLASS_MAPPINGS = {"SegformerClothesMask": SegformerClothesMask}
NODE_DISPLAY_NAME_MAPPINGS = {"SegformerClothesMask": "Clothes Mask (Segformer)"}