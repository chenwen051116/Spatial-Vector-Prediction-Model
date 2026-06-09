#!/usr/bin/env python3
from flask import Flask, request
from pathlib import Path
from datetime import datetime

SAVE_DIR = Path(__file__).parent / "uploads"
SAVE_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024

@app.route("/")
def index():
    files = sorted(SAVE_DIR.glob("*"))
    items = "".join(f"<li>{f.name} ({f.stat().st_size//1024} KB)</li>" for f in files)
    return f"""<!DOCTYPE html><html><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{{font-family:sans-serif;background:#0f172a;color:#e2e8f0;padding:20px;max-width:500px;margin:auto}}
h2{{margin-bottom:16px}}
input[type=file]{{display:block;width:100%;padding:10px;background:#1e293b;border:1px solid #334155;border-radius:8px;color:#e2e8f0;margin-bottom:12px}}
button{{width:100%;padding:14px;background:#16a34a;color:#fff;border:none;border-radius:8px;font-size:1rem;font-weight:700;cursor:pointer}}
.saved{{margin-top:20px;font-size:.85rem;color:#64748b}}
</style></head><body>
<h2>Upload Photo</h2>
<form method="POST" action="/upload" enctype="multipart/form-data">
  <input type="file" name="photo" accept="image/*" required>
  <button type="submit">Upload</button>
</form>
<div class="saved"><b>Saved ({len(files)}):</b><ul>{items or '<li>none yet</li>'}</ul></div>
</body></html>"""

@app.route("/upload", methods=["POST"])
def upload():
    f = request.files.get("photo")
    if not f:
        return "No file", 400
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{ts}_{f.filename}"
    path = SAVE_DIR / name
    f.save(path)
    print(f"Saved: {path}")
    return f"""<!DOCTYPE html><html><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{{font-family:sans-serif;background:#0f172a;color:#e2e8f0;padding:20px;text-align:center}}
a{{color:#60a5fa}}</style></head><body>
<h2>Saved!</h2><p>{name}</p><p>({path.stat().st_size//1024} KB)</p>
<br><a href="/">Upload another</a>
</body></html>"""

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=5055)
    a = p.parse_args()
    print(f"Open: http://localhost:{a.port}")
    print(f"Saves to: {SAVE_DIR}")
    app.run(host="0.0.0.0", port=a.port, debug=False)
