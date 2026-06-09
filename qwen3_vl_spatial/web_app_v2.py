#!/usr/bin/env python3
"""
Web portal for v2 Spatial Vector Prediction Model
Allows users to upload images and get spatial predictions
"""

import os
import json
import math
import base64
from pathlib import Path
from typing import Any
from io import BytesIO

os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCH_FUNCTION_MODE"] = "eager"

import torch
from PIL import Image
from flask import Flask, render_template, request, jsonify
from unsloth import FastVisionModel
from peft import PeftModel

# ============================================================================
# Configuration
# ============================================================================

MODEL_PATH = Path("qwen3_vl_spatial/runs/qwen3_vl_spatial_nocs_v2/adapter")
MAX_UPLOAD_SIZE = 50 * 1024 * 1024  # 50 MB
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "gif", "webp"}

# ============================================================================
# Flask App Setup
# ============================================================================

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE
app.config["UPLOAD_FOLDER"] = Path("uploads")
app.config["UPLOAD_FOLDER"].mkdir(exist_ok=True)

# ============================================================================
# Model Loading
# ============================================================================

print("Loading v2 model...")
model, tokenizer = FastVisionModel.from_pretrained(
    model_name="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
    load_in_4bit=True,
)
model = PeftModel.from_pretrained(model, str(MODEL_PATH))
FastVisionModel.for_inference(model)
print("✓ Model loaded successfully\n")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}\n")

# ============================================================================
# Utility Functions
# ============================================================================

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def parse_triplet(value: Any) -> list[float] | None:
    """Parse a triplet [x, y, z] value."""
    if not isinstance(value, list) or len(value) != 3:
        return None
    triplet: list[float] = []
    for entry in value:
        try:
            number = float(entry)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(number):
            return None
        triplet.append(number)
    return triplet


def l2_distance(a: list[float], b: list[float]) -> float:
    """Calculate L2 distance between two 3D points."""
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def image_to_base64(image: Image.Image) -> str:
    """Convert PIL Image to base64 string."""
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return base64.b64encode(buffer.getvalue()).decode()


# ============================================================================
# API Endpoints
# ============================================================================

@app.route("/")
def index():
    """Render the main page."""
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    API endpoint for spatial vector prediction.
    
    Form data:
      - image: uploaded image file
      - object_1_name: name of source object (optional)
      - object_2_name: name of target object (optional)
    
    Returns:
      JSON with prediction results or error message
    """
    try:
        # Validate request
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400
        
        file = request.files["image"]
        if file.filename == "":
            return jsonify({"error": "No file selected"}), 400
        
        if not allowed_file(file.filename):
            return jsonify({"error": "Invalid file type. Allowed: JPG, PNG, GIF, WebP"}), 400
        
        # Get object names (optional)
        object_1_name = request.form.get("object_1_name", "object_1")
        object_2_name = request.form.get("object_2_name", "object_2")
        
        # Load image
        image = Image.open(file.stream).convert("RGB")
        image_base64 = image_to_base64(image)
        
        # Create inference question
        question = (
            f'For objects "{object_1_name}" (source) and "{object_2_name}" (target), '
            'estimate their camera-space coordinates and the source-to-target vector. '
            'Return JSON only with keys: object_1_name, object_2_name, '
            'object_1_translation_m, object_2_translation_m, vector_object_1_to_2_m, distance_m.'
        )
        
        # Tokenize
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {"type": "image", "image": image},
                ],
            }
        ]
        text = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        inputs = tokenizer(
            text=text,
            images=[image],
            return_tensors="pt",
        ).to(device)
        
        # Generate prediction
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                use_cache=True,
                do_sample=False,
            )
        
        # Decode response
        response = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
        
        # Extract JSON
        json_start = response.find("{")
        json_end = response.rfind("}") + 1
        
        if json_start < 0 or json_end <= json_start:
            return jsonify({
                "error": "Failed to parse model response",
                "raw_response": response[:500]
            }), 500
        
        try:
            pred_json = json.loads(response[json_start:json_end])
        except json.JSONDecodeError as e:
            return jsonify({
                "error": f"Invalid JSON in response: {str(e)}",
                "raw_response": response[json_start:json_end][:500]
            }), 500
        
        # Parse predictions
        obj1_name = pred_json.get("object_1_name", object_1_name)
        obj2_name = pred_json.get("object_2_name", object_2_name)
        obj1_pos = parse_triplet(pred_json.get("object_1_translation_m"))
        obj2_pos = parse_triplet(pred_json.get("object_2_translation_m"))
        pred_vec = parse_triplet(pred_json.get("vector_object_1_to_2_m"))
        pred_dist = pred_json.get("distance_m")
        
        # Validate predictions
        if not obj1_pos:
            return jsonify({"error": "Failed to parse object_1_translation_m"}), 500
        if not obj2_pos:
            return jsonify({"error": "Failed to parse object_2_translation_m"}), 500
        if not pred_vec:
            return jsonify({"error": "Failed to parse vector_object_1_to_2_m"}), 500
        
        # Calculate metrics
        pred_dist_computed = l2_distance(obj1_pos, obj2_pos)
        
        # Build response
        result = {
            "success": True,
            "image": image_base64,
            "object_1": {
                "name": obj1_name,
                "translation": {
                    "x": round(obj1_pos[0], 4),
                    "y": round(obj1_pos[1], 4),
                    "z": round(obj1_pos[2], 4),
                    "description": f"({obj1_pos[0]:.4f}, {obj1_pos[1]:.4f}, {obj1_pos[2]:.4f})"
                },
                "translation_cm": {
                    "x": round(obj1_pos[0] * 100, 2),
                    "y": round(obj1_pos[1] * 100, 2),
                    "z": round(obj1_pos[2] * 100, 2),
                    "description": f"({obj1_pos[0]*100:.2f}, {obj1_pos[1]*100:.2f}, {obj1_pos[2]*100:.2f})"
                }
            },
            "object_2": {
                "name": obj2_name,
                "translation": {
                    "x": round(obj2_pos[0], 4),
                    "y": round(obj2_pos[1], 4),
                    "z": round(obj2_pos[2], 4),
                    "description": f"({obj2_pos[0]:.4f}, {obj2_pos[1]:.4f}, {obj2_pos[2]:.4f})"
                },
                "translation_cm": {
                    "x": round(obj2_pos[0] * 100, 2),
                    "y": round(obj2_pos[1] * 100, 2),
                    "z": round(obj2_pos[2] * 100, 2),
                    "description": f"({obj2_pos[0]*100:.2f}, {obj2_pos[1]*100:.2f}, {obj2_pos[2]*100:.2f})"
                }
            },
            "vector": {
                "source_to_target": {
                    "x": round(pred_vec[0], 4),
                    "y": round(pred_vec[1], 4),
                    "z": round(pred_vec[2], 4),
                    "description": f"({pred_vec[0]:.4f}, {pred_vec[1]:.4f}, {pred_vec[2]:.4f})"
                },
                "source_to_target_cm": {
                    "x": round(pred_vec[0] * 100, 2),
                    "y": round(pred_vec[1] * 100, 2),
                    "z": round(pred_vec[2] * 100, 2),
                    "description": f"({pred_vec[0]*100:.2f}, {pred_vec[1]*100:.2f}, {pred_vec[2]*100:.2f})"
                }
            },
            "distance": {
                "meters": round(pred_dist_computed, 4),
                "centimeters": round(pred_dist_computed * 100, 2),
                "description": f"{pred_dist_computed:.4f} m ({pred_dist_computed*100:.2f} cm)"
            },
            "model_info": {
                "name": "Spatial Vector v2",
                "type": "Qwen3-VL-8B + LoRA",
                "training": "BOP + NOCS (6,492 samples)",
                "expected_error": "2.92 cm (BOP) / 3.44 cm (NOCS)"
            }
        }
        
        return jsonify(result), 200
    
    except Exception as e:
        print(f"Error during prediction: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "error": f"Prediction failed: {str(e)}",
            "details": traceback.format_exc()
        }), 500


@app.route("/api/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "model": "v2 (BOP+NOCS)",
        "device": device,
        "version": "1.0"
    }), 200


@app.route("/api/info", methods=["GET"])
def info():
    """Get model information."""
    return jsonify({
        "model": {
            "name": "Spatial Vector v2",
            "description": "Fine-tuned Qwen3-VL for spatial coordinate prediction",
            "architecture": "Qwen3-VL-8B-Instruct + LoRA",
            "training_data": "BOP (4,692) + NOCS (1,800) = 6,492 samples",
            "parameters": {
                "lora_rank": 16,
                "lora_alpha": 16,
                "epochs": 2,
                "learning_rate": "2e-4"
            }
        },
        "performance": {
            "bop_in_domain": {
                "mean_error_cm": 2.92,
                "median_error_cm": 1.58,
                "samples": 262
            },
            "nocs_out_of_domain": {
                "mean_error_cm": 3.44,
                "median_error_cm": 2.74,
                "samples": 500
            }
        },
        "capabilities": [
            "Estimates camera-space coordinates for objects",
            "Calculates source-to-target vectors between objects",
            "Robust to real-world variations (lighting, materials, poses)",
            "Domain-invariant learning (works on synthetic and real data)"
        ]
    }), 200


# ============================================================================
# Error Handlers
# ============================================================================

@app.errorhandler(413)
def request_entity_too_large(error):
    return jsonify({"error": f"File too large. Max size: {MAX_UPLOAD_SIZE / 1024 / 1024:.0f} MB"}), 413


@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("🚀 Spatial Vector v2 Web Portal")
    print("="*70)
    print(f"Model:  {MODEL_PATH}")
    print(f"Device: {device}")
    print(f"GPU:    CUDA available" if torch.cuda.is_available() else "CPU only")
    print("="*70)
    print("Starting web server...")
    print("→ Open http://localhost:5000 in your browser")
    print("="*70 + "\n")
    
    app.run(host="0.0.0.0", port=5000, debug=False)
