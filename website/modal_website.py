"""
Deploy the Fitting Room website on Modal, next to the try-on model app (modal_app.py, "tryon-comfy").

The website runs on a small CPU container (no GPU). Accounts, uploaded photos and results are kept
on a Modal Volume, so they survive restarts. It sends try-on jobs to the model's API URL.

One-time (from this folder, with the same Modal account that runs the model):
    pip install modal
    modal setup                                   # skip if already logged in
    modal secret create tryon-website TRYON_API_URL=https://<workspace>--tryon-comfy-comfyserver-api.modal.run

Deploy (prints the permanent website link):
    modal deploy modal_website.py

Test without deploying (temporary link, stops on Ctrl+C):
    modal serve modal_website.py
"""
from pathlib import Path

import modal

HERE = Path(__file__).parent
DATA = "/data"                      # Volume mount: database, uploads, results, secret key

app = modal.App("tryon-website")
data_vol = modal.Volume.from_name("tryon-website-data", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("flask>=3.0", "pillow>=10.0", "requests>=2.31")
    .env({"INSTANCE_DIR": f"{DATA}/instance"})
    .add_local_dir(
        HERE, remote_path="/app",
        ignore=[".venv", ".venv/**", "instance", "instance/**", "**/__pycache__", "**/__pycache__/**",
                "*.bat", "Dockerfile", ".dockerignore", "SPACE_README.md"],
    )
)


@app.function(
    image=image,
    volumes={DATA: data_vol},
    secrets=[modal.Secret.from_name("tryon-website")],
    max_containers=1,               # one container, so the SQLite database has a single writer
    scaledown_window=300,           # stays warm 5 min after the last visitor, then costs nothing
    timeout=900,                    # a try-on can take minutes
)
@modal.concurrent(max_inputs=20)
@modal.wsgi_app()
def website():
    import sys
    sys.path.insert(0, "/app")
    import os
    os.chdir("/app")

    from flask import request
    from app import app as flask_app

    @flask_app.after_request
    def save_changes(response):
        # anything that changes data (register, upload, try-on) is saved to the Volume right away
        if request.method == "POST":
            data_vol.commit()
        return response

    return flask_app
