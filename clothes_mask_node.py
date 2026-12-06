"""
ComfyUI custom node: Try-On Mask (garment shape)

Inputs : person IMAGE, garment IMAGE, target
Outputs: MASK (1 = repaint), debug IMAGE (red = repaint, blue = protected)

The mask is the GARMENT'S OWN SILHOUETTE warped onto the person's pose
(so a hip-length kurta gets a hip-length mask even over a long dress),
plus the old garment above the new hem, minus face / hands / shoes.
Logic lives in garment_mask.py next to this file.
"""
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import garment_mask as gm  # noqa: E402

_seg_model = _seg_proc = None


def _load_seg():
    global _seg_model, _seg_proc
    if _seg_model is None:
        from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor
        src = os.environ.get("CLOTHES_SEG_MODEL", "")
        if not (src and os.path.isfile(os.path.join(src, "config.json"))):
            src = "mattmdjaga/segformer_b2_clothes"
        _seg_proc = SegformerImageProcessor.from_pretrained(src)
        _seg_model = AutoModelForSemanticSegmentation.from_pretrained(src).eval()
        if torch.cuda.is_available():
            _seg_model = _seg_model.cuda()
    return _seg_model, _seg_proc


def _segment(rgb):
    model, proc = _load_seg()
    H, W = rgb.shape[:2]
    inputs = {k: v.to(model.device) for k, v in proc(images=rgb, return_tensors="pt").items()}
    with torch.no_grad():
        logits = model(**inputs).logits
    return F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False).argmax(1)[0].cpu().numpy()


class TryOnMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "garment": ("IMAGE",),
                "target": (list(gm.REMOVE_LABELS.keys()), {"default": "top"}),
            },
            "optional": {
                "grow_percent": ("INT", {"default": 10, "min": 0, "max": 40}),
                "blur": ("INT", {"default": 10, "min": 0, "max": 60}),
                "use_segmentation": ("BOOLEAN", {"default": True}),
                "fill_below_hem": ("BOOLEAN", {"default": True}),
                "mode": (["garment", "below_hem"], {"default": "garment"}),
                "stats_tag": ("STRING", {"default": ""}),
                "hem": (["auto"] + list(gm.HEM_HINTS.keys()), {"default": "auto"}),
                "top_row": ("INT", {"default": -1, "min": -1, "max": 8192}),
            },
        }

    RETURN_TYPES = ("MASK", "IMAGE")
    RETURN_NAMES = ("mask", "debug")
    FUNCTION = "run"
    CATEGORY = "tryon"

    def run(self, image, garment, target, grow_percent=10, blur=10, use_segmentation=True, fill_below_hem=True, mode="garment", stats_tag="", hem="auto", top_row=-1):
        g = torch.clamp(garment[0] * 255, 0, 255).byte().cpu().numpy()      # RGB
        g_bgr = g[:, :, ::-1].copy()
        masks, debugs = [], []
        for img in image:
            rgb = torch.clamp(img * 255, 0, 255).byte().cpu().numpy()
            seg = _segment(rgb) if use_segmentation else None
            m, dbg = gm.build_mask(rgb, g_bgr, target, seg, grow_frac=grow_percent / 100.0, blur=blur,
                                   fill_below_hem=fill_below_hem, mode=mode, hem=hem, top_row=top_row)
            masks.append(torch.from_numpy(m))
            debugs.append(torch.from_numpy(dbg.astype(np.float32) / 255.0))
        # stats sidecar for the API: always written as <tag>_stats.json (tag defaults to "last")
        try:
            import json, folder_paths
            tag = stats_tag or "last"
            with open(os.path.join(folder_paths.get_output_directory(), f"{tag}_stats.json"), "w") as f:
                json.dump(dict(gm.LAST_STATS, mode=mode, target=target), f)
        except Exception as e:
            print("[tryon-mask] stats sidecar not written:", e)
        return torch.stack(masks), torch.stack(debugs)


NODE_CLASS_MAPPINGS = {"TryOnMask": TryOnMask, "SegformerClothesMask": TryOnMask}
NODE_DISPLAY_NAME_MAPPINGS = {"TryOnMask": "Try-On Mask (garment shape)", "SegformerClothesMask": "Try-On Mask (garment shape)"}