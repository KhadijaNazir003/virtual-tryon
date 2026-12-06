# Fitting Room — Virtual Try-On Website

A complete website for a virtual try-on project: users create a profile, pick a top and/or bottom from a catalogue, upload a photo, and get a try-on result. The result comes from the FLUX workflow in the folder above (`../modal_app.py`). Until its API link is set, the result panel shows a "model not connected" state, and every attempt is saved so you can check it later.

## Run it

From the repo root (Windows):
```powershell
cd website
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python app.py
```
Open http://127.0.0.1:5000.

The database (`instance/tryon.db`) and the 20 starter garments are created on the first run.
**The first account you register becomes the catalogue manager (admin).**

## Features

| Page | What it does |
|---|---|
| Home | Intro, how-it-works steps, featured garments |
| Create profile / Log in | Email + password accounts (hashed passwords) |
| Profile | Name, gender, age, height (cm or ft/in), weight (kg or lb), body shape, fit preference, usual sizes, saved try-on photo, delete account |
| Catalogue | Tops & bottoms. Filter by category, women/men/everyone (defaults to the profile's gender), type, colour, search and favourites. Pick one top and one bottom; a floating outfit tray follows you |
| Try-On Studio | 1) Upload or drag a photo (or use the saved one), 2) review the outfit and choose sizes, 3) result panel with idle, loading, awaiting-model, done (before/after + download) and error states |
| My Looks | History of every try-on with status badges, download and delete |
| Manage (admin) | Upload real garment images, hide or show items |

Uploaded person photos and results live in `instance/` and are only served to the account that owns them.

## Connecting the model

The model is the FLUX.1 Fill + ACE++ ComfyUI workflow in the repo root (`../workflow.json`, `../modal_app.py`). It needs a 24 GB NVIDIA GPU, so it runs as a separate HTTP API (on Modal, or ComfyUI on any GPU machine). The website calls it from **`tryon_model.py`**.

To connect it, create `instance\tryon.env`:

```
TRYON_API_URL=https://<workspace>--tryon-comfy-comfyserver-api.modal.run
TRYON_STEPS=20
TRYON_TURBO=0
```

Restart the app. The status pill turns green once `TRYON_API_URL` is set. Leave it empty to go back to "not connected" mode.

- Tops and dresses go to `POST /tryon/twopass`. Bottoms go to `POST /tryon`, then the site polls `GET /result/{id}`.
- For top + bottom, the top runs first, and the bottom is applied to that result.
- `garment_type` picks the mask: kurti and coat use `long_top`, palazzo and shalwar use `wide_bottom`.
- The call blocks the request until the image is ready, which takes about 1–2 minutes with 20 steps.

**Test without a GPU:** run `.venv\Scripts\python mock_api.py` in a second terminal. It serves the same routes on port 8189 and returns a tinted image. Then set `TRYON_API_URL=http://127.0.0.1:8189`.

## Deploying on Modal (permanent link)

`modal_website.py` runs the website as a second Modal app (`tryon-website`) on a CPU container, in the same workspace as the model app (`tryon-comfy`). Accounts, uploads and results live on the Volume `tryon-website-data`.

```bash
cd website
pip install modal                 # already installed if you deploy modal_app.py
modal secret create tryon-website TRYON_API_URL=https://<workspace>--tryon-comfy-comfyserver-api.modal.run
modal deploy modal_website.py     # prints https://<workspace>--tryon-website-website.modal.run
```

Get the exact `TRYON_API_URL` from the output of `modal deploy modal_app.py` (the `ComfyServer.api` line). The model app must be deployed with `modal deploy`, not `modal serve`, so its URL stays up.

## Garment catalogue

The catalogue was imported from the garment datasets `garments_female` (10 items) and `garments_male` (10 items). Names, categories, colours and descriptions are listed in `DATASET` in `catalogue_seed.py`. The imported images are in this repo, so the datasets themselves are not needed to run the site.

- The full-quality images are in `static/garments/ds_*.png`. These are what the model receives.
- 3:4 web thumbnails go in `static/garments/thumbs/`.
- Categories: **top**, **bottom** and **dress**. A dress replaces the top and bottom, and goes to the model as `dresses`.

To add more garments, use **Manage** in the top menu, or add rows to `DATASET` and restart the app. Files that are already imported are skipped.

## Project layout

```
app.py              Flask app: routes, database, API
tryon_model.py      client for the try-on API (FLUX workflow)
catalogue_seed.py   starter catalogue (garment names, categories, thumbnails)
mock_api.py         fake try-on API for testing without a GPU
templates/          HTML pages (Jinja)
static/css, js      styles and front-end logic
static/garments/    garment images
instance/           database, secret key, private uploads/results (git-ignore this)
```
