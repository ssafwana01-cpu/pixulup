"""
PixelUp — Photo Enhancer Backend (Improved)
Run: pip install flask pillow && python app.py
The server starts at http://localhost:5000
"""

from flask import Flask, request, send_file, jsonify
from PIL import Image, ImageEnhance, ImageOps, ImageFilter
import io

app = Flask(__name__)


@app.after_request
def add_cors_headers(response):
    """Allow cross-origin requests from the frontend."""
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "POST, GET, OPTIONS"
    return response


def enhance_image(image: Image.Image, strength: float = 1.0, upscale: int = 1) -> Image.Image:
    """
    Multi-step enhancement pipeline with pixelation prevention:
      1. Upscale       — LANCZOS resampling prevents pixelation on small images
      2. Auto-contrast — stretches histogram for better tonal range
      3. Sharpness     — brings out fine details (capped to avoid artifacts)
      4. Color boost   — makes colors more vivid
      5. Brightness    — gentle lift for underexposed areas
      6. Contrast      — adds punch and depth
      7. Unsharp mask  — crisp edge detail (gentler settings)
      8. Denoise       — smooths artifacts from aggressive sharpening
    """
    # Step 1: Upscale FIRST — this is the key to preventing pixelation
    if upscale > 1:
        new_w = image.width * upscale
        new_h = image.height * upscale
        image = image.resize((new_w, new_h), Image.LANCZOS)

    # Step 2: Auto-contrast (gentle cutoff based on strength)
    cutoff = 0.5 + 0.5 * strength
    image = ImageOps.autocontrast(image, cutoff=cutoff)

    # Step 3: Sharpen — controlled, max 1.8 to avoid oversharpening artifacts
    sharpness_val = 1.0 + 0.8 * strength
    image = ImageEnhance.Sharpness(image).enhance(min(sharpness_val, 1.8))

    # Step 4: Color / saturation boost
    color_val = 1.0 + 0.35 * strength
    image = ImageEnhance.Color(image).enhance(color_val)

    # Step 5: Slight brightness lift
    brightness_val = 1.0 + 0.05 * strength
    image = ImageEnhance.Brightness(image).enhance(brightness_val)

    # Step 6: Contrast boost
    contrast_val = 1.0 + 0.12 * strength
    image = ImageEnhance.Contrast(image).enhance(contrast_val)

    # Step 7: Unsharp mask — gentler settings to avoid halos and pixelation
    radius = 1.0 + 0.5 * strength
    percent = int(100 + 25 * strength)
    threshold = 4
    image = image.filter(
        ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold)
    )

    # Step 8: Light denoise pass at high strength to clean up artifacts
    if strength > 1.4:
        image = image.filter(ImageFilter.SMOOTH_MORE)
        image = ImageEnhance.Sharpness(image).enhance(1.0 + 0.3 * strength)

    return image


@app.route("/enhance", methods=["POST", "OPTIONS"])
def enhance():
    """Accept an image upload, enhance it, and return the result."""
    if request.method == "OPTIONS":
        return "", 204

    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    # Parse optional parameters
    strength = 1.0
    upscale = 1

    try:
        s = request.form.get("strength", "1.0")
        strength = max(0.1, min(2.0, float(s)))
    except (ValueError, TypeError):
        strength = 1.0

    try:
        u = request.form.get("upscale", "1")
        upscale = max(1, min(4, int(u)))
    except (ValueError, TypeError):
        upscale = 1

    try:
        image = Image.open(file.stream)

        # Cap max dimensions to prevent memory issues
        max_dim = 4096
        if image.width * upscale > max_dim or image.height * upscale > max_dim:
            upscale = min(max_dim // max(image.width, image.height), upscale)
            if upscale < 1:
                upscale = 1

        # Convert to RGB for consistent processing
        if image.mode not in ("RGB", "L"):
            image = image.convert("RGB")

        enhanced = enhance_image(image, strength=strength, upscale=upscale)

        # Save as high-quality PNG
        buffer = io.BytesIO()
        enhanced.save(buffer, format="PNG", compress_level=6)
        buffer.seek(0)

        return send_file(buffer, mimetype="image/png")
    except Exception as e:
        return jsonify({"error": f"Processing failed: {str(e)}"}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    print("PixelUp backend running at http://localhost:5000")
    app.run(debug=True, port=5000)