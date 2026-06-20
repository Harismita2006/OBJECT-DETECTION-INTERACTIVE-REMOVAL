# Run the DLCV Web App (Recommended: Virtual Env)

The web app uses YOLOv8 + (optional) **LaMa** for photorealistic inpainting.

Because LaMa dependencies can conflict with other globally installed packages, **use a virtual environment**.

## Windows (PowerShell)

From `d:\DLCV`:

```powershell
cd d:\DLCV
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python web_app.py
```

Then open:

- `http://localhost:5000`

## Notes

- The first time you use LaMa, it may download model weights (e.g. `big-lama.pt`). That is normal.
- If you see red dependency warnings in your terminal, it usually means you installed into a global environment with many unrelated packages. Using `.venv` avoids that.

