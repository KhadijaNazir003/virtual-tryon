"""
Garment-shaped ("AR") try-on mask.

mask = warp(garment silhouette -> body keypoints)
       ∪ (old garment pixels above the new hem)
       − (face/neck, hands+wrists, shoes)

Pure numpy/OpenCV + MediaPipe pose (+ optional segformer for the old garment).
Used by: tryon_mask_node.py (ComfyUI), app/modal_app.py (API), and the mirror client.

CLI:
    python garment_mask.py person.jpg garment.png out_mask.png --target top [--debug debug.png]
"""
import os
import numpy as np
import cv2

# ---------------------------------------------------------------- pose
_pose = None


def pose_keypoints(rgb):
    """dict of named (x,y) pixel keypoints, or None. Works with legacy and tasks MediaPipe APIs."""
    global _pose
    import mediapipe as mp
    H, W = rgb.shape[:2]
    if _pose is None:
        if hasattr(mp, "solutions"):
            _pose = ("legacy", mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1))
        else:
            from mediapipe.tasks import python as mpp
            from mediapipe.tasks.python import vision
            task = os.environ.get("POSE_LANDMARKER",
                                  os.path.join(os.path.dirname(os.path.abspath(__file__)), "pose_landmarker.task"))
            _pose = ("tasks", vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path=task), num_poses=1)))
    kind, model = _pose
    if kind == "legacy":
        res = model.process(rgb)
        if not res.pose_landmarks:
            return None
        lm = res.pose_landmarks.landmark
    else:
        res = model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not res.pose_landmarks:
            return None
        lm = res.pose_landmarks[0]
    P = lambda i: np.array([lm[i].x * W, lm[i].y * H], np.float32)
    return dict(nose=P(0), l_sh=P(11), r_sh=P(12), l_el=P(13), r_el=P(14), l_wr=P(15), r_wr=P(16),
                l_hip=P(23), r_hip=P(24), l_knee=P(25), r_knee=P(26), l_ank=P(27), r_ank=P(28))


# ---------------------------------------------------------------- garment silhouette
def garment_alpha(garment_bgr_or_bgra):
    """Binary silhouette of the garment from a product photo (uses alpha if present, else background colour)."""
    g = garment_bgr_or_bgra
    if g.ndim == 3 and g.shape[2] == 4 and (g[:, :, 3] < 250).any():
        a = (g[:, :, 3] > 127).astype(np.uint8)
    else:
        rgb = g[:, :, :3]
        bg = np.median(np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]), axis=0)
        a = (np.abs(rgb.astype(np.int16) - bg.astype(np.int16)).sum(2) > 40).astype(np.uint8)
    a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(a)
    if cnts:
        cv2.drawContours(out, [max(cnts, key=cv2.contourArea)], -1, 1, -1)
    return out


def garment_anchors(sil, target):
    """Key points on the garment silhouette: shoulder-line ends, hem centre (+ cuff ends for tops)."""
    ys, xs = np.where(sil > 0)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    h = y1 - y0
    if target in ("bottom", "wide_bottom"):
        # waistband row ~3% down; hem = bottom; left/right hem extents
        row = int(y0 + 0.03 * h)
        wx = np.where(sil[row] > 0)[0]
        hem_row = int(y1 - 0.02 * h)
        hx = np.where(sil[hem_row] > 0)[0]
        return dict(waist_l=(wx.min(), row), waist_r=(wx.max(), row),
                    hem_l=(hx.min(), hem_row), hem_r=(hx.max(), hem_row))
    # tops / dresses: shoulder row ~10% down, hem bottom centre, cuffs = outermost points below shoulder row
    row = int(y0 + 0.10 * h)
    sx = np.where(sil[row] > 0)[0]
    below = sil[row:, :]
    bys, bxs = np.where(below > 0)
    li = bxs.argmin(); ri = bxs.argmax()
    return dict(sh_l=(sx.min(), row), sh_r=(sx.max(), row),
                cuff_l=(bxs[li], bys[li] + row), cuff_r=(bxs[ri], bys[ri] + row),
                hem=((x0 + x1) / 2, y1))


HEM_HINTS = {"cropped": -0.35, "waist": -0.2, "hip": 0.0, "thigh": 0.35, "knee": 0.60, "midi": 0.82, "ankle": 1.0}   # fraction hip -> ankle (negative = above the hip)


def warp_silhouette(sil, anchors, k, target, H, W, hem="auto"):
    """Piecewise-affine warp of the garment silhouette onto the body keypoints. Returns HxW uint8."""
    sh_w = float(np.linalg.norm(k["l_sh"] - k["r_sh"]))
    hip_mid = (k["l_hip"] + k["r_hip"]) / 2
    if target in ("bottom", "wide_bottom"):
        ank_mid = (k["l_ank"] + k["r_ank"]) / 2
        hem_y = ank_mid[1] - 0.02 * H
        LAST_STATS["body_hem_y"] = float(hem_y)
        waist_pad = 0.18 * sh_w
        src = np.float32([anchors["waist_l"], anchors["waist_r"], anchors["hem_l"], anchors["hem_r"]])
        dst = np.float32([[k["r_hip"][0] - waist_pad, hip_mid[1] - 0.12 * sh_w],
                          [k["l_hip"][0] + waist_pad, hip_mid[1] - 0.12 * sh_w],
                          [k["r_ank"][0] - 0.45 * sh_w, hem_y], [k["l_ank"][0] + 0.45 * sh_w, hem_y]])
        M = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(sil, M, (W, H), flags=cv2.INTER_NEAREST)

    # tops/dresses: use shoulders + hem for the body, then add sleeves from the keypoint chain.
    # Side pose: measured shoulder width shrinks vs torso height; widen the silhouette to compensate
    # so a turned body and the far arm are still fully covered.
    torso_h = float(np.linalg.norm(hip_mid - (k["l_sh"] + k["r_sh"]) / 2))
    turn = _turn_amount(k, sh_w, torso_h)
    side_scale = 1.0 + 0.7 * turn                      # up to ~1.7x wider sleeves when turned
    sh_pad = (0.12 + 0.25 * turn) * sh_w
    # garment image-left = wearer's right (r_*), which is image-left in the person photo too
    src = np.float32([anchors["sh_l"], anchors["sh_r"], anchors["hem"]])
    knee_y = (k["l_knee"][1] + k["r_knee"][1]) / 2
    # hem position: scale garment length by shoulder width ratio, clamp to body
    g_len = anchors["hem"][1] - anchors["sh_l"][1]
    g_shw = anchors["sh_r"][0] - anchors["sh_l"][0]
    hem_y = k["l_sh"][1] + g_len * (sh_w / max(g_shw, 1)) * 1.05
    ank_y = (k["l_ank"][1] + k["r_ank"][1]) / 2
    # tops are capped just below the knee; a dress may run to the ankle (midi / maxi)
    low_cap = ank_y - 0.02 * H if target == "dress" else knee_y + 0.35 * (ank_y - knee_y)
    hem_y = float(np.clip(hem_y, hip_mid[1] - 0.3 * (ank_y - hip_mid[1]), min(H - 1, low_cap)))   # cropped tops may end above the hip
    if hem in HEM_HINTS:   # explicit length from SKU data overrides the flat-lay estimate
        hem_y = float(hip_mid[1] + HEM_HINTS[hem] * (ank_y - hip_mid[1]))
    LAST_STATS["body_hem_y"] = float(hem_y)   # body hem, independent of how far the sleeves hang
    dst = np.float32([[k["r_sh"][0] - sh_pad, k["r_sh"][1]], [k["l_sh"][0] + sh_pad, k["l_sh"][1]],
                      [(k["l_sh"][0] + k["r_sh"][0]) / 2, hem_y]])
    M = cv2.getAffineTransform(src, dst)
    body = cv2.warpAffine(sil, M, (W, H), flags=cv2.INTER_NEAREST)
    if turn > 0.05:
        # horizontal dilation only (ellipse wider than tall) so the hem height is unchanged
        kx = max(3, int(0.25 * sh_w * turn)); ky = 3
        body = cv2.dilate(body, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kx + 1, 2 * ky + 1)))

    # sleeves: garment sleeve length relative to its shoulder width -> fraction of the arm
    sleeve_len = max(np.linalg.norm(np.array(anchors["cuff_l"]) - np.array(anchors["sh_l"])),
                     np.linalg.norm(np.array(anchors["cuff_r"]) - np.array(anchors["sh_r"])))
    frac = float(np.clip(sleeve_len / max(g_shw, 1) * 0.9, 0.15, 1.1))   # 1.0 ≈ to the wrist
    sleeves = np.zeros((H, W), np.uint8)
    sleeve_t = int(0.30 * sh_w * side_scale)   # thinner tube: the old-garment segmentation adds the real sleeve outline
    for sh, el, wr in (("l_sh", "l_el", "l_wr"), ("r_sh", "r_el", "r_wr")):
        upper = np.linalg.norm(k[el] - k[sh]); lower = np.linalg.norm(k[wr] - k[el])
        total = frac * (upper + lower)
        if total <= upper:
            end = k[sh] + (k[el] - k[sh]) * (total / max(upper, 1))
            pts = [k[sh], end]
        else:
            end = k[el] + (k[wr] - k[el]) * min(1.0, (total - upper) / max(lower, 1))
            pts = [k[sh], k[el], end]
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(sleeves, tuple(np.int32(a)), tuple(np.int32(b)), 1, sleeve_t)
    collar = np.zeros((H, W), np.uint8)
    c = ((k["l_sh"] + k["r_sh"]) / 2); c[1] -= 0.10 * sh_w
    cv2.circle(collar, tuple(np.int32(c)), int(0.28 * sh_w), 1, -1)
    return np.maximum(np.maximum(body, sleeves), collar)



def _turn_amount(k, sh_w, torso_h):
    """0 = frontal, 1 = strong side pose. Uses two cues so narrow shoulders alone don't trigger it:
    shoulder width / torso height AND hip width / shoulder width (hips stay wide when frontal)."""
    hip_w = float(np.linalg.norm(k["l_hip"] - k["r_hip"]))
    r1 = sh_w / max(torso_h, 1.0)            # frontal ~0.5-0.7 (MediaPipe shoulders sit inboard)
    r2 = hip_w / max(sh_w, 1.0)              # frontal ~0.5-0.8; side pose both shrink -> r2 stays ~ but r1 drops
    t1 = np.clip((0.45 - r1) / 0.20, 0.0, 1.0)
    # only count it as turned if hips are ALSO narrow in absolute terms (relative to torso height)
    t2 = np.clip((0.30 - hip_w / max(torso_h, 1.0)) / 0.15, 0.0, 1.0)
    return float(min(t1, t2))

# ---------------------------------------------------------------- protection
def protected_regions(k, seg, H, W):
    """1 where we must never repaint: face/hair/neck, hands+wrists, shoes/bag."""
    p = np.zeros((H, W), np.uint8)
    sh_w = float(np.linalg.norm(k["l_sh"] - k["r_sh"]))
    if seg is not None:
        for lbl in (1, 2, 3, 11, 9, 10, 16):          # hat, hair, glasses, face, shoes, bag
            p[seg == lbl] = 1
    # neck column: only the strip between the shoulders' inner thirds, down to a bit above the shoulder line,
    # so the collar/neckline area of the new garment stays repaintable
    # Protect the head and only the upper neck. Everything from ~chin height down to the
    # shoulders stays repaintable so a new collar / neckline can be drawn there.
    sh_y = (k["l_sh"][1] + k["r_sh"][1]) / 2
    chin_y = k["nose"][1] + 0.38 * sh_w            # approx chin
    neck_y = min(chin_y + 0.12 * sh_w, sh_y - 0.30 * sh_w)
    xl = k["r_sh"][0] + 0.34 * sh_w; xr = k["l_sh"][0] - 0.34 * sh_w
    cv2.fillPoly(p, [np.int32([[xl, 0], [xr, 0], [xr, neck_y], [xl, neck_y]])], 1)
    cv2.circle(p, tuple(np.int32(k["nose"])), int(0.36 * sh_w), 1, -1)
    for wr, el in (("l_wr", "l_el"), ("r_wr", "r_el")):
        d = k[wr] - k[el]; n = np.linalg.norm(d) + 1e-6
        # hand only: a capsule starting just beyond the wrist, so an old sleeve cuff at the wrist stays repaintable
        start = k[wr] + d / n * 0.06 * sh_w
        hand_c = k[wr] + d / n * 0.24 * sh_w
        cv2.circle(p, tuple(np.int32(hand_c)), int(0.12 * sh_w), 1, -1)
        cv2.line(p, tuple(np.int32(start)), tuple(np.int32(hand_c)), 1, int(0.18 * sh_w))
    return cv2.dilate(p, np.ones((5, 5), np.uint8))


# ---------------------------------------------------------------- main
LAST_STATS = {}
REMOVE_LABELS = {"top": (4, 7, 17), "long_top": (4, 7, 17), "dress": (4, 5, 6, 7, 8, 17),
                 "bottom": (5, 6), "wide_bottom": (5, 6)}


def build_mask(person_rgb, garment_bgra, target="top", seg=None, grow_frac=0.10, blur=10, fill_below_hem=True,
               mode="garment", hem="auto", top_row=-1):
    """
    mode = "garment"   : mask for the new garment (default)
    mode = "below_hem" : only the old garment BELOW the new garment's hem (for a second, lower-body pass)
    top_row : for BOTTOM targets only. Row of the upper garment's hem: nothing above it is repainted (so the
              top stays layered over the new bottom) and any old clothing below it (old trousers, the remnant of a
              long kurta/dress) is added to the repaint area. -1 = detect automatically from the photo
              (hem of the upper-clothes label, else the hip line); >= 0 = use that row (e.g. the hem_y the
              top pass reported in an outfit chain).
    """
    """
    person_rgb : HxWx3 uint8 RGB
    garment_bgra: product photo (BGR or BGRA)
    seg        : optional HxW int label map from segformer (old-garment removal + protection)
    returns (mask float32 HxW in [0,1], debug_rgb uint8)
    """
    H, W = person_rgb.shape[:2]
    LAST_STATS.clear()
    k = pose_keypoints(person_rgb)
    sil = garment_alpha(garment_bgra)
    if sil.mean() < 0.02:
        raise RuntimeError("garment silhouette is empty: the 'garment' input must be the garment product photo "
                           "(plain background), not a blank/white image. In a below_hem pass, feed the blank image to "
                           "the Clothe node only and keep the real garment on the mask node.")
    if k is None:
        # fallback: old garment only
        m = np.zeros((H, W), np.uint8) if seg is None else np.isin(seg, REMOVE_LABELS[target]).astype(np.uint8)
        prot = np.zeros((H, W), np.uint8)
        hem_y = H
    else:
        anchors = garment_anchors(sil, target)
        m = warp_silhouette(sil, anchors, k, target, H, W, hem)
        sh_w = float(np.linalg.norm(k["l_sh"] - k["r_sh"]))
        torso_h = float(np.linalg.norm((k["l_hip"] + k["r_hip"]) / 2 - (k["l_sh"] + k["r_sh"]) / 2))
        turn = _turn_amount(k, sh_w, torso_h)
        grow = max(3, int(grow_frac * (1.0 + 1.5 * turn) * max(sh_w, 0.45 * torso_h)))
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
        ys = np.where(m.any(1))[0]
        hem_y = int(ys.max()) if len(ys) else H
        # the mask's lowest row may be a sleeve cuff, not the hem (long sleeves on a cropped top):
        # use the body hem from the warp (+ grow) so "below the hem" means below the garment's body
        if "body_hem_y" in LAST_STATS:
            hem_y = int(min(hem_y, LAST_STATS["body_hem_y"] + grow))
        if seg is not None:
            old = np.isin(seg, REMOVE_LABELS[target]).astype(np.uint8)
            # grow the old-garment region so its hem and cuff edges fall fully inside the repaint area
            og = max(3, int(0.035 * H))
            old = cv2.dilate(old, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * og + 1, 2 * og + 1)))
            if mode == "below_hem":
                # start slightly below the new hem so the model sees the new garment's edge as finished;
                # an explicit top_row (measured on the painted image) overrides the mask-derived hem
                top_y = min(H - 1, int(top_row) if top_row >= 0 else hem_y + int(0.03 * H))
                below = np.zeros((H, W), np.uint8); below[top_y:, :] = 1
                target_below = (old & below).astype(np.uint8)
                if target_below.mean() > 0.01:
                    # original photo: the old garment's own labels tell us exactly where it ends
                    m = target_below
                else:
                    # pass-1 image: the leftover old garment is no longer labelled as the target garment
                    # (segformer reads it as skirt/pants). Take any clothing below the hem, capped at the knee.
                    any_cloth = np.isin(seg, (4, 5, 6, 7, 8, 17)).astype(np.uint8)
                    any_cloth = cv2.dilate(any_cloth, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * og + 1, 2 * og + 1)))
                    m = (any_cloth & below).astype(np.uint8)
                    knee_y = (k["l_knee"][1] + k["r_knee"][1]) / 2
                    m[int(knee_y + 0.04 * H):, :] = 0
                # never touch hands, face, shoes
                prot = protected_regions(k, seg, H, W)
                m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8)).astype(np.float32)
                m[prot == 1] = 0
                if blur > 0:
                    m = cv2.GaussianBlur(m, (0, 0), blur); m[prot == 1] = 0
                # HARD top edge: nothing above the start row may be touched, so the new garment's hem
                # is a crisp boundary the model cannot extend across
                m[:top_y, :] = 0
                m = np.clip(m, 0, 1)
                frac = float((m > 0.5).mean())
                LAST_STATS.clear()
                LAST_STATS.update(dict(pose=True, turn=0.0, mask=frac, old_below_hem=-1.0, hem_y=int(hem_y), top_row=int(top_y)))
                print(f"[tryon-mask] mode=below_hem mask={frac:.3f} top_row={top_y}")
                dbg = person_rgb.astype(np.float32); a = (0.6 * m)[..., None]
                dbg = dbg * (1 - a) + np.array([220, 30, 30], np.float32) * a
                return m, np.clip(dbg, 0, 255).astype(np.uint8)
            if target in ("bottom", "wide_bottom"):
                # ---- bottom under an existing (or just-painted) top: layer order = top over bottom
                if top_row < 0:
                    upper = np.where((seg == 4).any(1))[0]          # upper-clothes label rows
                    hip_y = (k["l_hip"][1] + k["r_hip"][1]) / 2
                    top_row = int(upper.max() - 0.01 * H) if len(upper) and upper.max() > hip_y * 0.9 else int(hip_y)
                top_row = int(np.clip(top_row, 0, H - 1))
                below = np.zeros((H, W), np.uint8); below[top_row:, :] = 1
                # old trousers/skirt + any other clothing left below the top's hem (long kurta / dress remnant)
                any_cloth = np.isin(seg, (4, 5, 6, 7, 8, 17)).astype(np.uint8)
                any_cloth = cv2.dilate(any_cloth, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * og + 1, 2 * og + 1)))
                m = np.maximum(m, old)
                m = np.maximum(m, any_cloth & below)
                m[:top_row, :] = 0                                  # hard edge: the top is never touched
                LAST_STATS["top_row"] = int(top_row)
            elif fill_below_hem:
                # the whole old garment is repainted: above the new hem it becomes the new garment,
                # below it the model continues whatever is around it (trousers, skin) per the prompt
                m = np.maximum(m, old)
            else:
                above = np.zeros((H, W), np.uint8); above[: min(H, hem_y + int(0.03 * H)), :] = 1
                m = np.maximum(m, old & above)
        prot = protected_regions(k, seg, H, W)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8)).astype(np.float32)
    m[prot == 1] = 0
    if blur > 0:
        m = cv2.GaussianBlur(m, (0, 0), blur)
        m[prot == 1] = 0
    if target in ("bottom", "wide_bottom") and seg is not None and k is not None and top_row >= 0:
        m[:top_row, :] = 0                                          # re-apply after blur
    m = np.clip(m, 0, 1)
    frac = float((m > 0.5).mean())
    sil_frac = float(sil.mean())
    # how much old garment lies below the new hem (drives the two-pass decision)
    below_frac = 0.0
    if seg is not None and k is not None:
        oldg = np.isin(seg, REMOVE_LABELS[target])
        below_frac = float(oldg[min(H - 1, hem_y + int(0.03 * H)):, :].mean())
    LAST_STATS.update(dict(pose=k is not None, turn=turn if k is not None else -1, mask=frac,
                           old_below_hem=below_frac, hem_y=int(hem_y)))
    print(f"[tryon-mask] old_below_hem={below_frac:.3f}")
    print(f"[tryon-mask] pose={'ok' if k is not None else 'NONE'} turn={turn if k is not None else -1:.2f} silhouette={sil_frac:.3f} "
          f"mask={frac:.3f} target={target} seg={'yes' if seg is not None else 'no'}")
    if frac < 0.01:
        raise RuntimeError(
            f"empty try-on mask (covers {frac*100:.2f}% of image): "
            f"pose={'detected' if k is not None else 'NOT detected'}, garment silhouette={sil_frac*100:.1f}% of garment image, "
            f"segmentation={'used' if seg is not None else 'not used'}. "
            "Check the person is upright/front-facing and the garment photo has a plain background.")
    # debug: solid red tint where repaint (visible on light clothes too), blue where protected
    dbg = person_rgb.astype(np.float32)
    red = np.array([220, 30, 30], np.float32)
    a = (0.6 * m)[..., None]
    dbg = dbg * (1 - a) + red * a
    dbg[prot == 1] = dbg[prot == 1] * 0.4 + np.array([40, 60, 255], np.float32) * 0.6
    return m, np.clip(dbg, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("person"); ap.add_argument("garment"); ap.add_argument("out")
    ap.add_argument("--target", default="top", choices=list(REMOVE_LABELS))
    ap.add_argument("--debug")
    ap.add_argument("--seg", help="optional label map png from segformer")
    a = ap.parse_args()
    person = cv2.cvtColor(cv2.imread(a.person), cv2.COLOR_BGR2RGB)
    garment = cv2.imread(a.garment, cv2.IMREAD_UNCHANGED)
    seg = cv2.imread(a.seg, cv2.IMREAD_GRAYSCALE) if a.seg else None
    m, dbg = build_mask(person, garment, a.target, seg)
    cv2.imwrite(a.out, (m * 255).astype(np.uint8))
    if a.debug:
        cv2.imwrite(a.debug, cv2.cvtColor(dbg, cv2.COLOR_RGB2BGR))
    print("wrote", a.out)