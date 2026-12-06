"""
Catalogue seed: imports the garment datasets from D:\\fyp\\dataset into the site.

- Originals are copied to static/garments/ (these full-quality files go to the
  try-on model).
- A 3:4 web thumbnail is made for each one in static/garments/thumbs/ (shown
  on the site).

To add more garments, either use the "Manage" page or add rows to DATASET
below and restart the app (rows whose file is already imported are skipped).
"""
import os

from PIL import Image

DATASET_ROOT = r"D:\fyp\dataset"

TYPE_LABELS = {
    "tshirt": "T-shirt", "longsleeve": "Long-sleeve", "shirt": "Shirt", "blouse": "Blouse",
    "kurti": "Kurti", "polo": "Polo", "hoodie": "Hoodie", "sweater": "Sweater",
    "jacket": "Jacket", "puffer": "Puffer jacket", "coat": "Coat",
    "jeans": "Jeans", "trousers": "Trousers", "palazzo": "Palazzo pants", "shalwar": "Shalwar",
    "joggers": "Joggers", "shorts": "Shorts", "skirt": "Skirt",
    "balloon": "Balloon pants", "wideleg": "Wide-leg trousers",
    "dress": "Dress", "other": "Other",
}

SIZES = {"top": "XS,S,M,L,XL,XXL", "bottom": "26,28,30,32,34,36,38", "dress": "XS,S,M,L,XL"}

# folder, file, name, category, type, gender, colour, hex, fabric, description
DATASET = [
    # ---- garments_female ----
    ("garments_female", "Generated Image October 23, 2026 - 1_03AM.png", "Embroidered Maroon Kurti", "top", "kurti", "women",
     "Maroon", "#6E1F2B", "Cotton lawn", "Deep maroon kurti with white floral embroidery and scalloped sleeves."),
    ("garments_female", "Generated Image October 23, 2026 - 1_06AM.png", "Black Embroidered Kurti", "top", "kurti", "women",
     "Black", "#1F1F21", "Cotton", "Black tunic kurti with silver-white embroidery on the neckline and hem."),
    ("garments_female", "Generated Image October 23, 2026 - 1_07AM.png", "Faux Fur Jacket", "top", "jacket", "women",
     "Olive", "#7D7458", "Faux fur", "Cosy cropped faux-fur jacket with a collar."),
    ("garments_female", "Generated Image October 23, 2026 - 1_10AM.png", "Double-Breasted Long Coat", "top", "coat", "women",
     "Camel", "#D3BC9F", "Wool blend", "Classic camel coat with double-breasted buttons."),
    ("garments_female", "Generated Image October 23, 2026 - 1_11AM.png", "Zip-Up Overshirt", "top", "jacket", "women",
     "Powder Blue", "#B9D3DC", "Cotton fleece", "Soft zip-up overshirt with a collar and chest pocket."),
    ("garments_female", "Generated Image October 23, 2026 - 1_12AM.png", "Pleated Wide Trousers", "bottom", "trousers", "women",
     "Stone", "#CFC7B4", "Crepe", "High-waisted trousers with front pleats and a wide leg."),
    ("garments_female", "Generated Image October 23, 2026 - 1_13AM (1).png", "Embroidered Palazzo Pants", "bottom", "palazzo", "women",
     "Blush Pink", "#D9A9A3", "Cotton", "Flowing palazzo pants with embroidered hem."),
    ("garments_female", "Generated Image October 23, 2026 - 1_13AM.png", "Polka Dot Midi Dress", "dress", "dress", "women",
     "Black", "#1F1F21", "Crepe", "Black midi dress with white polka dots and short sleeves."),
    ("garments_female", "Generated Image October 23, 2026 - 1_43AM.png", "Cuffed Shalwar", "bottom", "shalwar", "women",
     "Sage", "#8FA98A", "Cotton", "Relaxed pleated shalwar with gathered cuffs."),
    ("garments_female", "Generated Image October 23, 2026 _07AM.png", "V-Neck Sleeveless Dress", "dress", "dress", "women",
     "Mauve", "#A86E66", "Crepe", "Fit-and-flare sleeveless dress with a V-neck."),
    # ---- garments_male ----
    ("garments_male", "F0203110622_2.png", "Denim Shorts", "bottom", "shorts", "men",
     "Light Wash", "#7E9BBE", "Denim", "Relaxed knee-length denim shorts."),
    ("garments_male", "F0292125904_1.png", "Essential Tee", "top", "tshirt", "men",
     "Charcoal", "#5A5D66", "Cotton jersey", "Boxy short-sleeve tee in charcoal grey."),
    ("garments_male", "F0332101116_2.png", "Hooded Puffer Jacket", "top", "puffer", "men",
     "Olive", "#4B5139", "Nylon, padded", "Warm hooded puffer jacket."),
    ("garments_male", "F0633107816_1_copy.png", "Oversized Hoodie", "top", "hoodie", "men",
     "Mocha", "#9C8270", "Cotton fleece", "Relaxed pullover hoodie with a kangaroo pocket."),
    ("garments_male", "F0889109625_2_copy.png", "Baggy Cargo Jeans", "bottom", "jeans", "men",
     "Mid Blue", "#5E7FA8", "Denim", "Wide baggy jeans with cargo pockets."),
    ("garments_male", "F0895109908_2_copy.png", "Straight Leg Jeans", "bottom", "jeans", "men",
     "Washed Black", "#3A3B3E", "Denim", "Straight-leg jeans in a washed black."),
    ("garments_male", "F2135106901_4_copy.png", "Striped Knit Polo", "top", "polo", "men",
     "Black & Cream", "#2E2B28", "Knit cotton", "Striped knit polo with an open collar."),
    ("garments_male", "F2244106001_1.png", "Long Sleeve Tee", "top", "longsleeve", "men",
     "White", "#F5F5F3", "Cotton jersey", "Clean white long-sleeve tee."),
    ("garments_male", "img1.png", "Sleeveless Hoodie", "top", "hoodie", "men",
     "Chocolate", "#4B2A22", "Cotton fleece", "Sleeveless hoodie with drawstrings."),
    ("garments_male", "trouser.png", "Cuffed Joggers", "bottom", "joggers", "men",
     "Olive", "#74704F", "Cotton fleece", "Drawstring joggers with cuffed ankles."),
    # ---- garments_female, added 2026-12-06 (new rows go at the end so existing image names stay the same) ----
    ("garments_female", "Burgundy Balloon Pants-6.png", "Burgundy Balloon Pants", "bottom", "balloon", "women",
     "Burgundy", "#7A1F2B", "Crepe", "Voluminous burgundy balloon pants with a high gathered waist and cuffed ankles."),
    ("garments_female", "Burgundy Wide-Leg Trousers-1.png", "Burgundy Wide-Leg Trousers", "bottom", "wideleg", "women",
     "Burgundy", "#5C1A26", "Suiting fabric", "High-waisted burgundy trousers with front pleats and a flowing wide leg."),
    ("garments_female", "Burgundy_top.png", "Burgundy Floral Peplum Top", "top", "blouse", "women",
     "Burgundy", "#7B1E2E", "Printed chiffon", "Square-neck peplum top with a gold floral print, balloon sleeves and a tasselled tie."),
    ("garments_female", "Classic Blue Denim Knee-Length Jorts-4.png", "Denim Knee-Length Jorts", "bottom", "shorts", "women",
     "Mid blue", "#5B7896", "Denim", "Classic washed-blue denim shorts with a relaxed knee-length leg."),
    ("garments_female", "Embroidered Purple Pleated Pants-2.png", "Embroidered Purple Pleated Pants", "bottom", "shalwar", "women",
     "Purple", "#4B1E4F", "Silk blend", "Deep purple pleated pants with gold motifs and embroidered waistband and cuffs."),
    ("garments_female", "Mauve Embroidered Palazzo Skirt-3.png", "Mauve Embroidered Palazzo Skirt", "bottom", "skirt", "women",
     "Mauve", "#C98A93", "Silk blend", "Full-length flared mauve skirt with gold embroidery and a heavily worked hem."),
    ("garments_female", "Olive Green Utility Cargo Pants-5.png", "Olive Utility Cargo Pants", "bottom", "trousers", "women",
     "Olive", "#5E6B3A", "Cotton twill", "Relaxed olive cargo pants with side pockets and a straight wide leg."),
    ("garments_female", "trousers.png", "Beige Pleated Wide-Leg Trousers", "bottom", "wideleg", "women",
     "Beige", "#D9D2C0", "Suiting fabric", "Tailored beige trousers with double front pleats and a wide straight leg."),
]


def _corner_color(img):
    """Average colour of the four corners - used to pad the thumbnail seamlessly."""
    w, h = img.size
    pts = [(2, 2), (w - 3, 2), (2, h - 3), (w - 3, h - 3)]
    px = [img.getpixel(p) for p in pts]
    return tuple(sum(c[i] for c in px) // len(px) for i in range(3))


def make_thumb(src, dst, size=(600, 800)):
    """Pad to 3:4 using the background colour, resize, save as WEBP."""
    img = Image.open(src)
    if img.mode != "RGB":
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(rgba)
        img = bg.convert("RGB")
    w, h = img.size
    tw, th = size
    if w / h > tw / th:
        cw, ch = w, round(w * th / tw)
    else:
        cw, ch = round(h * tw / th), h
    canvas = Image.new("RGB", (cw, ch), _corner_color(img))
    canvas.paste(img, ((cw - w) // 2, (ch - h) // 2))
    canvas = canvas.resize(size, Image.LANCZOS)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    canvas.save(dst, "WEBP", quality=86)


def thumb_name(image_name):
    return os.path.splitext(image_name)[0] + ".webp"


def build(out_dir, existing_images=()):
    """Copy dataset images + thumbnails into out_dir; return rows not yet in the DB."""
    rows = []
    counters = {}
    for folder, fname, name, cat, gtype, gender, color, hex_, fabric, desc in DATASET:
        counters[gender] = counters.get(gender, 0) + 1
        image = f"ds_{gender}_{counters[gender]:02d}_{gtype}.png"
        if image in existing_images:
            continue
        src = os.path.join(DATASET_ROOT, folder, fname)
        dst = os.path.join(out_dir, image)
        if not os.path.exists(dst):
            # the imported copy ships with the repo; the D:\fyp original is only needed to import it the first time
            if not os.path.exists(src):
                print(f"[catalogue] missing dataset file, skipped: {src}")
                continue
            # re-save as PNG so every file matches its extension
            Image.open(src).save(dst, "PNG")
        thumb = os.path.join(out_dir, "thumbs", thumb_name(image))
        if not os.path.exists(thumb):
            make_thumb(dst, thumb)
        rows.append({"name": name, "category": cat, "type": gtype, "gender": gender, "color": color,
                     "hex": hex_, "fabric": fabric, "description": desc,
                     "sizes": SIZES[cat], "image": image})
    return rows
