import os
import numpy as np
from PIL import Image
import tensorflow as tf
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename

# Initialize Flask application
app = Flask(__name__)

# Security: Limit maximum upload size to 5MB
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024

# Security: Define allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# Load the signature verification model
# The model has been verified as a binary classifier outputting a single probability value.
MODEL_PATH = 'model.keras'
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file '{MODEL_PATH}' not found in the root directory.")

print("Loading model. Please wait...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully.")

def allowed_file(filename):
    """Check if the file extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def home():
    """Render the main dashboard interface."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload, security verification, preprocessing, and model inference."""
    # 1. Security Check: Verify file is present in the request
    if 'file' not in request.files:
        return jsonify({
            "success": False,
            "error": "No file part in the request."
        }), 400
        
    file = request.files['file']
    
    # 2. Security Check: Verify a filename was selected
    if file.filename == '':
        return jsonify({
            "success": False,
            "error": "No file selected for upload."
        }), 400
        
    # 3. Security Check: Validate file type and verify image integrity
    if file and allowed_file(file.filename):
        # Sanitize filename using secure_filename to prevent directory traversal attacks
        filename = secure_filename(file.filename)
        
        try:
            # Open the image using Pillow to verify it is a valid, uncorrupted image
            # file.stream allows reading directly from memory without saving to disk
            img = Image.open(file.stream)
            img.verify()  # Verifies the image header is intact
            
            # Re-open the stream for processing since verify() closes the stream
            file.stream.seek(0)
            img = Image.open(file.stream)
            
            # 4. Preprocessing: Convert image to grayscale
            img = img.convert('L')
            
            # Resize image to 224x224 using high-quality Lanczos resampling
            img = img.resize((224, 224), Image.Resampling.LANCZOS)
            
            # Convert image to numpy array and scale to [0, 1] matching training pipeline
            img_array = np.array(img, dtype=np.float32) / 255.0
            
            # Expand dimensions to match expected input shape: (1, 224, 224, 1)
            img_array = np.expand_dims(img_array, axis=-1)  # (224, 224, 1)
            img_array = np.expand_dims(img_array, axis=0)   # (1, 224, 224, 1)
            
            # 5. Model Inference: Run the prediction
            prediction = model.predict(img_array)
            p = float(prediction[0][0])
            
            # 6. Postprocessing: Map output probability to classes (Alphabetical: Forged=0, Genuine=1)
            # Threshold at 0.5
            if p >= 0.5:
                class_label = "Genuine"
                confidence = p * 100.0
            else:
                class_label = "Forged"
                confidence = (1.0 - p) * 100.0
                
            return jsonify({
                "success": True,
                "prediction": class_label,
                "confidence": round(confidence, 2)
            })
            
        except Exception as e:
            # Handle corrupted images or processing failures gracefully
            return jsonify({
                "success": False,
                "error": "Invalid or corrupted image file. Please upload a clean image."
            }), 400
            
    else:
        return jsonify({
            "success": False,
            "error": "File type not allowed. Supported formats: PNG, JPG, JPEG."
        }), 400

@app.errorhandler(413)
def request_entity_too_large(error):
    """Global handler for file upload size limit (exceeding 5MB)."""
    return jsonify({
        "success": False,
        "error": "File size exceeds the 5MB limit. Please upload a smaller signature image."
    }), 413

if __name__ == '__main__':
    # Bind to localhost on port 5000
    app.run(host='127.0.0.1', port=5000, debug=True)
