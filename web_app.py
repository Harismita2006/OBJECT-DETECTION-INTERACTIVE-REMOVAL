import base64
import io
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, render_template_string, request
from ultralytics import YOLO

from utils.visualization import create_colored_mask, visualize_segmentation


app = Flask(__name__)


# Load model once at startup for faster requests
MODEL_PATH = "yolov8n-seg.pt"
model = YOLO(MODEL_PATH)

# Optional: LaMa inpainting backend (photorealistic object removal)
_lama = None
_lama_import_error = None
try:
    from simple_lama_inpainting import SimpleLama  # type: ignore
    from PIL import Image  # type: ignore

    _lama = SimpleLama()
except Exception as exc:  # noqa: BLE001
    _lama_import_error = exc


def image_to_base64(img_bgr) -> str:
    """Convert a BGR OpenCV image to base64-encoded JPEG string."""
    success, buffer = cv2.imencode(".jpg", img_bgr)
    if not success:
        raise ValueError("Could not encode image")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def base64_to_image(data: str) -> np.ndarray:
    """Convert a base64-encoded image (JPEG/PNG) back to a BGR OpenCV array."""
    raw = base64.b64decode(data)
    file_bytes = np.frombuffer(raw, np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode base64 image data")
    return img


def lama_inpaint(image_bgr: np.ndarray, mask_255: np.ndarray) -> np.ndarray:
    """
    Photorealistic inpainting using LaMa (if available).
    mask_255: uint8 mask where 255 indicates pixels to remove/inpaint.
    """
    if _lama is None:
        raise RuntimeError(
            "LaMa backend is not installed. Install with: pip install simple-lama-inpainting "
            f"(import error: {_lama_import_error})"
        )

    mask = (mask_255 > 0).astype(np.uint8) * 255
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    pil_image = Image.fromarray(image_rgb)
    pil_mask = Image.fromarray(mask).convert("L")

    out_pil = _lama(pil_image, pil_mask)
    out_rgb = np.array(out_pil)
    out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
    return out_bgr


def _prep_inpaint_mask(mask_255: np.ndarray, dilate_px: int = 9, feather_px: int = 3) -> np.ndarray:
    """
    Prepare an object mask for inpainting by dilating (to include edges) and lightly feathering.
    Returns uint8 mask in [0,255].
    """
    if mask_255.dtype != np.uint8:
        mask_255 = mask_255.astype(np.uint8)

    m = (mask_255 > 0).astype(np.uint8) * 255

    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
        m = cv2.dilate(m, k, iterations=1)

    if feather_px > 0:
        m = cv2.GaussianBlur(m, (0, 0), sigmaX=feather_px, sigmaY=feather_px)
        m = (m > 10).astype(np.uint8) * 255

    return m


def _match_color_lab(src_bgr: np.ndarray, ref_bgr: np.ndarray, mask_01: np.ndarray) -> np.ndarray:
    """
    Basic color transfer: match mean/std in LAB for src under mask to ref under inverse-mask.
    Keeps it lightweight but helps realism.
    """
    src = src_bgr.astype(np.float32)
    ref = ref_bgr.astype(np.float32)
    mask = (mask_01 > 0).astype(np.uint8)
    if mask.sum() < 10:
        return src_bgr

    src_lab = cv2.cvtColor(src.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)

    m = mask.astype(bool)
    for c in range(3):
        s = src_lab[:, :, c][m]
        r = ref_lab[:, :, c][~m] if (~m).sum() > 10 else ref_lab[:, :, c].reshape(-1)

        s_mean, s_std = float(s.mean()), float(s.std() + 1e-6)
        r_mean, r_std = float(r.mean()), float(r.std() + 1e-6)

        src_lab[:, :, c][m] = (src_lab[:, :, c][m] - s_mean) * (r_std / s_std) + r_mean

    out = cv2.cvtColor(np.clip(src_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    return out


def _seamless_paste(
    dest_bgr: np.ndarray,
    obj_bgr: np.ndarray,
    obj_mask_01: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> np.ndarray:
    """
    Paste object into dest using Poisson blending (seamlessClone) at the target region.
    """
    h, w = dest_bgr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return dest_bgr

    region_w = x2 - x1
    region_h = y2 - y1

    obj_resized = cv2.resize(obj_bgr, (region_w, region_h), interpolation=cv2.INTER_AREA)
    mask_resized = cv2.resize(obj_mask_01.astype(np.uint8), (region_w, region_h), interpolation=cv2.INTER_NEAREST)
    mask_resized = (mask_resized > 0).astype(np.uint8) * 255

    # Feather edges to avoid cutout look
    mask_resized = cv2.GaussianBlur(mask_resized, (0, 0), sigmaX=2.0, sigmaY=2.0)
    mask_resized = (mask_resized > 10).astype(np.uint8) * 255

    # Color match object to local background before blending
    ref_region = dest_bgr[y1:y2, x1:x2].copy()
    obj_resized = _match_color_lab(obj_resized, ref_region, (mask_resized > 0).astype(np.uint8))

    center = (x1 + region_w // 2, y1 + region_h // 2)

    # seamlessClone wants src and mask same size, and returns full-sized image
    try:
        blended = cv2.seamlessClone(obj_resized, dest_bgr, mask_resized, center, cv2.NORMAL_CLONE)
    except cv2.error:
        # Fallback to simple alpha composite if seamlessClone fails
        alpha = (mask_resized.astype(np.float32) / 255.0)[:, :, None]
        dest_bgr = dest_bgr.copy()
        dest_bgr[y1:y2, x1:x2] = (ref_region * (1 - alpha) + obj_resized * alpha).astype(np.uint8)
        blended = dest_bgr
    return blended


def build_visuals_from_result(image_bgr: np.ndarray, result):
    """
    From a YOLO result and original image, build:
    - annotated image
    - colored mask overlay
    - list of extracted object crops (with labels/confidence)
    """
    annotated = visualize_segmentation(image_bgr, result, show_labels=True, show_conf=True)
    mask_overlay = create_colored_mask(image_bgr, result, alpha=0.5)

    object_crops = []

    if result.boxes is not None and len(result.boxes) > 0:
        if result.masks is not None:
            for box, mask in zip(result.boxes, result.masks.data):
                cls_id = int(box.cls[0].cpu().numpy())
                conf = float(box.conf[0].cpu().numpy())
                class_name = result.names[cls_id]

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

                mask_np = mask.cpu().numpy()
                if mask_np.shape != image_bgr.shape[:2]:
                    mask_np = cv2.resize(
                        mask_np.astype(np.float32),
                        (image_bgr.shape[1], image_bgr.shape[0]),
                    )

                binary_mask = (mask_np > 0.5).astype(np.uint8)

                extracted = image_bgr.copy()
                extracted[binary_mask == 0] = [255, 255, 255]

                padding = 10
                x1_crop = max(0, x1 - padding)
                y1_crop = max(0, y1 - padding)
                x2_crop = min(image_bgr.shape[1], x2 + padding)
                y2_crop = min(image_bgr.shape[0], y2 + padding)

                cropped = extracted[y1_crop:y2_crop, x1_crop:x2_crop]
                object_crops.append(
                    {
                        "label": class_name,
                        "confidence": conf,
                        "image": cropped,
                    }
                )
        else:
            for box in result.boxes:
                cls_id = int(box.cls[0].cpu().numpy())
                conf = float(box.conf[0].cpu().numpy())
                class_name = result.names[cls_id]
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

                padding = 10
                x1_crop = max(0, x1 - padding)
                y1_crop = max(0, y1 - padding)
                x2_crop = min(image_bgr.shape[1], x2 + padding)
                y2_crop = min(image_bgr.shape[0], y2 + padding)

                cropped = image_bgr[y1_crop:y2_crop, x1_crop:x2_crop]
                object_crops.append(
                    {
                        "label": class_name,
                        "confidence": conf,
                        "image": cropped,
                    }
                )

    return annotated, mask_overlay, object_crops


def run_inference_on_array(image_bgr: np.ndarray):
    """
    Run YOLOv8 instance segmentation on a BGR image array and return:
    - annotated image
    - colored mask overlay
    - list of extracted object crops
    """
    results = model.predict(
        source=image_bgr,
        conf=0.25,
        iou=0.45,
        save=False,
        verbose=False,
    )

    result = results[0]
    return build_visuals_from_result(image_bgr, result)


TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>DLCV Instance Segmentation Demo</title>
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <style>
    :root {
      --bg: #0b1020;
      --bg-alt: #141824;
      --card-bg: #181e30;
      --accent: #4f46e5;
      --accent-soft: rgba(79, 70, 229, 0.15);
      --text: #f9fafb;
      --muted: #9ca3af;
      --border: #272b3b;
      --danger: #ef4444;
    }
    * {
      box-sizing: border-box;
    }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: radial-gradient(circle at top left, #111827, #020617 55%, #020617 100%);
      color: var(--text);
      min-height: 100vh;
    }
    .page {
      max-width: 1200px;
      margin: 0 auto;
      padding: 32px 16px 48px;
    }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 28px;
    }
    .title-block h1 {
      margin: 0 0 4px;
      font-size: 1.8rem;
      letter-spacing: 0.02em;
    }
    .title-block p {
      margin: 0;
      font-size: 0.9rem;
      color: var(--muted);
    }
    .badge {
      padding: 4px 10px;
      border-radius: 999px;
      background: var(--accent-soft);
      color: #c7d2fe;
      font-size: 0.75rem;
      border: 1px solid rgba(129, 140, 248, 0.3);
    }
    .layout {
      display: grid;
      grid-template-columns: minmax(0, 360px) minmax(0, 1fr);
      gap: 20px;
      align-items: flex-start;
    }
    @media (max-width: 900px) {
      .layout {
        grid-template-columns: minmax(0, 1fr);
      }
    }
    .card {
      background: linear-gradient(145deg, rgba(15, 23, 42, 0.95), rgba(17, 24, 39, 0.98));
      border-radius: 18px;
      padding: 18px 18px 20px;
      border: 1px solid rgba(148, 163, 184, 0.15);
      box-shadow:
        0 18px 60px rgba(15, 23, 42, 0.8),
        0 0 0 1px rgba(15, 23, 42, 0.9);
      backdrop-filter: blur(18px);
    }
    .card h2 {
      margin: 0 0 10px;
      font-size: 1.1rem;
    }
    .card p {
      margin: 0 0 16px;
      font-size: 0.85rem;
      color: var(--muted);
    }
    .upload-zone {
      border-radius: 14px;
      border: 1px dashed rgba(148, 163, 184, 0.6);
      padding: 18px 14px;
      background: radial-gradient(circle at top left, rgba(79, 70, 229, 0.14), rgba(15, 23, 42, 0.9));
      display: flex;
      flex-direction: column;
      gap: 10px;
      align-items: center;
      text-align: center;
    }
    .upload-zone input[type="file"] {
      display: none;
    }
    .upload-label {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 8px 14px;
      border-radius: 999px;
      border: 1px solid rgba(129, 140, 248, 0.6);
      background: rgba(15, 23, 42, 0.9);
      color: #e5e7eb;
      cursor: pointer;
      font-size: 0.8rem;
      transition: all 0.16s ease;
    }
    .upload-label:hover {
      background: rgba(79, 70, 229, 0.14);
      transform: translateY(-1px);
      box-shadow: 0 8px 18px rgba(30, 64, 175, 0.55);
    }
    .upload-label span.icon {
      width: 20px;
      height: 20px;
      border-radius: 999px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      background: linear-gradient(135deg, #4f46e5, #38bdf8);
      font-size: 0.9rem;
    }
    .hint {
      font-size: 0.8rem;
      color: var(--muted);
    }
    .hint span {
      color: #e5e7eb;
    }
    .actions {
      display: flex;
      justify-content: flex-end;
      margin-top: 12px;
    }
    button.primary {
      border: none;
      border-radius: 999px;
      padding: 8px 18px;
      background: linear-gradient(135deg, #4f46e5, #0ea5e9);
      color: white;
      font-weight: 500;
      font-size: 0.85rem;
      cursor: pointer;
      box-shadow:
        0 12px 30px rgba(37, 99, 235, 0.6),
        0 0 0 1px rgba(59, 130, 246, 0.6);
      transition: all 0.14s ease;
    }
    button.primary:hover {
      transform: translateY(-1px);
      box-shadow:
        0 16px 36px rgba(37, 99, 235, 0.9),
        0 0 0 1px rgba(37, 99, 235, 0.9);
    }
    button.primary:active {
      transform: translateY(0);
      box-shadow:
        0 8px 18px rgba(15, 23, 42, 0.9),
        0 0 0 1px rgba(15, 23, 42, 0.9);
    }
    .error {
      margin-top: 8px;
      padding: 8px 10px;
      border-radius: 10px;
      background: rgba(248, 113, 113, 0.12);
      color: #fecaca;
      font-size: 0.8rem;
      border: 1px solid rgba(248, 113, 113, 0.4);
    }
    .results-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
      margin-top: 6px;
    }
    @media (max-width: 700px) {
      .results-grid {
        grid-template-columns: minmax(0, 1fr);
      }
    }
    .result-card {
      background: radial-gradient(circle at top left, rgba(15, 23, 42, 0.94), rgba(15, 23, 42, 0.98));
      border-radius: 14px;
      padding: 10px 10px 12px;
      border: 1px solid rgba(75, 85, 99, 0.6);
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .result-card header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 2px;
    }
    .result-card header h3 {
      margin: 0;
      font-size: 0.95rem;
    }
    .result-card header span {
      font-size: 0.75rem;
      color: var(--muted);
    }
    .image-wrapper {
      border-radius: 12px;
      overflow: hidden;
      background: #020617;
      border: 1px solid rgba(15, 23, 42, 0.95);
      max-height: 420px;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .image-wrapper img {
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
    }
    .objects-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
      gap: 10px;
      margin-top: 6px;
      max-height: 420px;
      overflow-y: auto;
      padding-right: 4px;
    }
    .object-card {
      background: linear-gradient(145deg, #020617, #020617);
      border-radius: 10px;
      padding: 6px 6px 8px;
      border: 1px solid rgba(55, 65, 81, 0.9);
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .object-card header {
      display: flex;
      flex-direction: column;
      gap: 2px;
      margin: 0 0 2px;
    }
    .object-card header h4 {
      margin: 0;
      font-size: 0.8rem;
    }
    .object-card header span {
      margin: 0;
      font-size: 0.75rem;
      color: var(--muted);
    }
    .object-card .thumb {
      border-radius: 8px;
      overflow: hidden;
      background: #020617;
      border: 1px solid rgba(15, 23, 42, 0.95);
      aspect-ratio: 1 / 1;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .object-card .thumb img {
      width: 100%;
      height: 100%;
      object-fit: contain;
    }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.7rem;
      background: rgba(20, 83, 45, 0.3);
      color: #bbf7d0;
    }
    .pill span.dot {
      width: 7px;
      height: 7px;
      border-radius: 999px;
      background: #22c55e;
    }
    .empty-state {
      font-size: 0.8rem;
      color: var(--muted);
      border-radius: 10px;
      padding: 10px;
      border: 1px dashed rgba(55, 65, 81, 0.8);
      text-align: center;
    }
    .select-toggle {
      display: flex;
      align-items: center;
      gap: 6px;
      margin-top: 4px;
      font-size: 0.75rem;
      color: var(--muted);
    }
    .select-toggle input[type="checkbox"] {
      accent-color: var(--accent);
      width: 12px;
      height: 12px;
    }
    .replacement-block {
      margin-top: 10px;
      padding-top: 8px;
      border-top: 1px dashed rgba(55, 65, 81, 0.8);
      display: flex;
      flex-direction: column;
      gap: 8px;
      font-size: 0.8rem;
      color: var(--muted);
    }
    .replacement-file {
      display: inline-flex;
      align-items: center;
      gap: 8px;
    }
    .replacement-file input[type="file"] {
      font-size: 0.76rem;
      color: var(--muted);
    }
    .edited-label {
      font-size: 0.75rem;
      color: #a5b4fc;
    }
    footer {
      margin-top: 28px;
      font-size: 0.75rem;
      color: var(--muted);
      text-align: center;
    }
  </style>
</head>
<body>
  <div class="page">
    <header>
      <div class="title-block">
        <h1>DLCV Instance Segmentation</h1>
        <p>Upload an image to see annotated, masked, and extracted objects – all inline on this page.</p>
      </div>
      <div class="badge">YOLOv8 · Instance Segmentation</div>
    </header>

    <div class="layout">
      <section class="card">
        <h2>Upload image</h2>
        <p>Select any photo and the model will detect objects, draw masks, and show cropped objects.</p>

        <form method="POST" enctype="multipart/form-data">
          <input type="hidden" name="action" value="detect" />
          <div class="upload-zone" id="upload-zone">
            <label class="upload-label" for="image">
              <span class="icon">⬆</span>
              <span>Choose image</span>
            </label>
            <input id="image" name="image" type="file" accept="image/*" required />
            <div class="hint">
              <span>Supported</span>: JPG, PNG · Recommended size ≤ 2–3MP
            </div>
          </div>
          <div class="actions">
            <button class="primary" type="submit">Run segmentation</button>
          </div>
        </form>

        {% if error %}
        <div class="error">{{ error }}</div>
        {% endif %}
      </section>

      <section class="card">
        <h2>Results</h2>
        <p>All outputs are rendered directly below – nothing is downloaded as files.</p>

        {% if annotated_img or mask_img or objects %}
        {% if edited_img %}
        <div class="result-card" style="margin-bottom: 14px;">
          <header>
            <h3>Edited image</h3>
            <span class="edited-label">Objects removed and replacement (if provided) added</span>
          </header>
          <div class="image-wrapper">
            <img src="data:image/jpeg;base64,{{ edited_img }}" alt="Edited result" />
          </div>
        </div>
        {% endif %}

        <div class="results-grid">
          <div class="result-card">
            <header>
              <h3>Annotated image</h3>
              <span>Bounding boxes, labels & masks</span>
            </header>

            <div class="image-wrapper">
              {% if annotated_img %}
              <img src="data:image/jpeg;base64,{{ annotated_img }}" alt="Annotated result" />
              {% else %}
              <div class="empty-state">Upload an image to see the annotated result.</div>
              {% endif %}
            </div>
          </div>

          <div class="result-card">
            <header>
              <h3>Mask overlay</h3>
              <span>Colored instance masks</span>
            </header>

            <div class="image-wrapper">
              {% if mask_img %}
              <img src="data:image/jpeg;base64,{{ mask_img }}" alt="Mask overlay" />
              {% else %}
              <div class="empty-state">Upload an image to see the mask overlay.</div>
              {% endif %}
            </div>
          </div>
        </div>

        <div class="result-card" style="margin-top: 14px;">
          <header>
            <h3>Extracted objects</h3>
            {% if objects and objects|length > 0 %}
              <span>{{ objects|length }} objects detected</span>
            {% else %}
              <span>No objects yet</span>
            {% endif %}
          </header>

          {% if objects and objects|length > 0 %}
          <form method="POST" enctype="multipart/form-data">
            <input type="hidden" name="action" value="edit" />
            <input type="hidden" name="original_image_b64" value="{{ original_image_b64 }}" />
            <div class="objects-grid">
              {% for obj in objects %}
              <article class="object-card">
                <header>
                  <h4>{{ obj.label }}</h4>
                  <span>Confidence: {{ "%.2f"|format(obj.confidence) }}</span>
                </header>
                <div class="thumb">
                  <img src="data:image/jpeg;base64,{{ obj.image }}" alt="{{ obj.label }}" />
                </div>
                <label class="select-toggle">
                  <input type="checkbox" name="remove_ids" value="{{ loop.index0 }}" />
                  <span>Remove this object</span>
                </label>
              </article>
              {% endfor %}
            </div>

            <div class="replacement-block">
              <div>Optionally upload a new image to place where the removed objects were:</div>
              <div class="replacement-file">
                <strong>Replacement:</strong>
                <input id="replacement" name="replacement" type="file" accept="image/*" />
              </div>
              <label class="select-toggle">
                <input type="checkbox" name="realistic_blend" value="1" checked />
                <span>Realistic blend (recommended)</span>
              </label>
              <div>Selected objects will be removed; if a replacement is provided, it will be segmented and blended into the scene.</div>
            </div>

            <div class="actions">
              <button class="primary" type="submit">Apply removal / replacement</button>
            </div>
          </form>
          {% else %}
          <div class="empty-state">
            Objects that the model finds will appear here as separate crops.
          </div>
          {% endif %}
        </div>
        {% else %}
        <div class="empty-state" style="margin-top: 8px;">
          Upload an image on the left to see the segmentation results here.
        </div>
        {% endif %}
      </section>
    </div>

    <footer>
      Powered by YOLOv8 instance segmentation. All processing happens on the server; this UI only displays the results.
    </footer>
  </div>

  <script>
    const fileInput = document.getElementById("image");
    const uploadZone = document.getElementById("upload-zone");

    if (fileInput && uploadZone) {
      uploadZone.addEventListener("click", () => fileInput.click());
      fileInput.addEventListener("change", () => {
        if (fileInput.files && fileInput.files[0]) {
          uploadZone.querySelector(".hint").innerHTML =
            "<span>Selected</span>: " + fileInput.files[0].name;
        }
      });
    }
  </script>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    annotated_b64 = None
    mask_b64 = None
    objects_payload = []
    edited_b64 = None
    original_image_b64 = None
    error = None

    if request.method == "POST":
        action = request.form.get("action", "detect")

        try:
            if action == "detect":
                file = request.files.get("image")
                if not file or file.filename == "":
                    error = "Please choose an image file first."
                else:
                    in_mem = file.read()
                    file_bytes = np.frombuffer(in_mem, np.uint8)
                    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                    if image_bgr is None:
                        raise ValueError("Could not read the uploaded image.")

                    annotated, mask_overlay, object_crops = run_inference_on_array(image_bgr)

                    annotated_b64 = image_to_base64(annotated)
                    mask_b64 = image_to_base64(mask_overlay)
                    original_image_b64 = image_to_base64(image_bgr)

                    for obj in object_crops:
                        obj_b64 = image_to_base64(obj["image"])
                        objects_payload.append(
                            {
                                "label": obj["label"],
                                "confidence": obj["confidence"],
                                "image": obj_b64,
                            }
                        )

            elif action == "edit":
                original_image_b64 = request.form.get("original_image_b64")
                if not original_image_b64:
                    raise ValueError("Original image data is missing. Please run segmentation again.")

                image_bgr = base64_to_image(original_image_b64)

                # Run model once on the original image
                results = model.predict(
                    source=image_bgr,
                    conf=0.25,
                    iou=0.45,
                    save=False,
                    verbose=False,
                )
                result = results[0]

                annotated, mask_overlay, object_crops = build_visuals_from_result(image_bgr, result)
                annotated_b64 = image_to_base64(annotated)
                mask_b64 = image_to_base64(mask_overlay)

                for obj in object_crops:
                    obj_b64 = image_to_base64(obj["image"])
                    objects_payload.append(
                        {
                            "label": obj["label"],
                            "confidence": obj["confidence"],
                            "image": obj_b64,
                        }
                    )

                # Determine which objects to remove
                raw_ids = request.form.getlist("remove_ids")
                if not raw_ids:
                    raise ValueError("No objects were selected for removal.")

                remove_ids = sorted({int(idx) for idx in raw_ids})

                if result.boxes is None or len(result.boxes) == 0:
                    raise ValueError("No detected objects available to remove.")

                max_idx = len(result.boxes) - 1
                if any(idx < 0 or idx > max_idx for idx in remove_ids):
                    raise ValueError("Selected object indices are out of range.")

                # Build a combined mask for all selected objects
                h, w = image_bgr.shape[:2]
                combined_mask = np.zeros((h, w), dtype=np.uint8)

                if result.masks is not None:
                    for idx in remove_ids:
                        mask = result.masks.data[idx]
                        mask_np = mask.cpu().numpy()
                        if mask_np.shape != (h, w):
                            mask_np = cv2.resize(mask_np.astype(np.float32), (w, h))
                        combined_mask[mask_np > 0.5] = 255
                else:
                    # Fall back to bounding boxes if masks are unavailable
                    for idx in remove_ids:
                        box = result.boxes[idx]
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                        combined_mask[y1:y2, x1:x2] = 255

                # Inpaint to remove selected objects.
                # Prefer LaMa for photorealistic fill; fall back to OpenCV if unavailable.
                inpaint_mask = _prep_inpaint_mask(combined_mask, dilate_px=13, feather_px=0)
                try:
                    cleaned = lama_inpaint(image_bgr, inpaint_mask)
                except Exception:
                    # Fallback: OpenCV inpainting
                    area_ratio = float((inpaint_mask > 0).sum()) / float(h * w)
                    method = cv2.INPAINT_TELEA if area_ratio < 0.06 else cv2.INPAINT_NS
                    inpaint_radius = 7 if area_ratio < 0.06 else 9
                    cleaned = cv2.inpaint(image_bgr, inpaint_mask, inpaint_radius, method)

                # Optionally paste a replacement image into each removed region
                replacement_file = request.files.get("replacement")
                realistic = request.form.get("realistic_blend") == "1"

                if replacement_file and replacement_file.filename:
                    rep_bytes = replacement_file.read()
                    rep_arr = np.frombuffer(rep_bytes, np.uint8)
                    replacement_bgr = cv2.imdecode(rep_arr, cv2.IMREAD_COLOR)
                    if replacement_bgr is None:
                        raise ValueError("Could not read the replacement image.")

                    # Segment the main object in the replacement image
                    rep_results = model.predict(
                        source=replacement_bgr,
                        conf=0.25,
                        iou=0.45,
                        save=False,
                        verbose=False,
                    )
                    rep_result = rep_results[0]

                    if rep_result.boxes is None or len(rep_result.boxes) == 0:
                        raise ValueError("No object detected in the replacement image.")

                    # Pick the highest-confidence detection
                    best_idx = int(rep_result.boxes.conf.argmax().cpu().numpy())
                    rep_box = rep_result.boxes[best_idx]
                    x1_r, y1_r, x2_r, y2_r = rep_box.xyxy[0].cpu().numpy().astype(int)
                    x1_r, y1_r = max(0, x1_r), max(0, y1_r)
                    x2_r, y2_r = min(replacement_bgr.shape[1], x2_r), min(
                        replacement_bgr.shape[0], y2_r
                    )
                    if x2_r <= x1_r or y2_r <= y1_r:
                        raise ValueError("Replacement object box is invalid.")

                    obj_crop = replacement_bgr[y1_r:y2_r, x1_r:x2_r].copy()

                    # Build an alpha mask from the segmentation mask, if available
                    if rep_result.masks is not None:
                        rep_mask = rep_result.masks.data[best_idx]
                        rep_mask_np = rep_mask.cpu().numpy()
                        if rep_mask_np.shape != replacement_bgr.shape[:2]:
                            rep_mask_np = cv2.resize(
                                rep_mask_np.astype(np.float32),
                                (replacement_bgr.shape[1], replacement_bgr.shape[0]),
                            )
                        rep_binary = (rep_mask_np > 0.5).astype(np.uint8)
                        obj_mask_full = rep_binary[y1_r:y2_r, x1_r:x2_r]
                    else:
                        obj_mask_full = np.ones(
                            (y2_r - y1_r, x2_r - x1_r), dtype=np.uint8
                        )

                    edited = cleaned.copy()
                    for idx in remove_ids:
                        box = result.boxes[idx]
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w, x2), min(h, y2)
                        if x2 <= x1 or y2 <= y1:
                            continue

                        if realistic:
                            edited = _seamless_paste(
                                edited,
                                obj_crop,
                                obj_mask_full,
                                x1,
                                y1,
                                x2,
                                y2,
                            )
                        else:
                            region_w = x2 - x1
                            region_h = y2 - y1

                            resized_obj = cv2.resize(obj_crop, (region_w, region_h))
                            resized_mask = cv2.resize(
                                obj_mask_full.astype(np.uint8), (region_w, region_h)
                            )
                            resized_mask = (resized_mask > 0.5).astype(np.uint8)

                            region = edited[y1:y2, x1:x2]
                            inv_mask = 1 - resized_mask

                            region_bg = region * inv_mask[:, :, None]
                            region_fg = resized_obj * resized_mask[:, :, None]
                            edited[y1:y2, x1:x2] = region_bg + region_fg
                else:
                    edited = cleaned

                edited_b64 = image_to_base64(edited)

            else:
                error = "Unknown action requested."

        except Exception as exc:  # noqa: BLE001
            error = f"Failed to process image: {exc}"

    return render_template_string(
        TEMPLATE,
        annotated_img=annotated_b64,
        mask_img=mask_b64,
        objects=objects_payload,
        edited_img=edited_b64,
        original_image_b64=original_image_b64,
        error=error,
    )


if __name__ == "__main__":
    # For local development. Disable Flask debug reloader to avoid
    # unnecessary restarts triggered by changes inside site-packages
    # (e.g., PyTorch internals).
    app.run(host="0.0.0.0", port=5000, debug=False)

