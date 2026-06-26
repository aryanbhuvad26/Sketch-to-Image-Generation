# Flask Backend - Sketch to Photo with Criminal Database Search
# Complete Integration with Pix2Pix + Face Recognition

from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms
import io
import base64
import numpy as np
import os
import pickle
from deepface import DeepFace
from scipy.spatial.distance import cosine
import pandas as pd

app = Flask(__name__)
CORS(app)

# ========================================
# CONFIGURATION
# ========================================
class Config:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Image settings
    img_size = 256
    
    # Paths
    checkpoint_path = "results/checkpoints/checkpoint_epoch_batch_para_500.pth"  # Model checkpoint
    database_path = "face_database_cache1.pkl"  # database file for matching
    criminal_records_csv = "criminal_records.csv"  # criminal records CSV
    
    # Face recognition settings
    face_model = "Facenet"  # DeepFace model
    threshold = 0.40  # Distance threshold for matching
    top_k = 5  # Number of top matches to return

config = Config()

print(f"✓ Using device: {config.device}")

# ========================================
# PIX2PIX GENERATOR MODEL
# ========================================
class UNetDown(nn.Module):
    def __init__(self, in_channels, out_channels, normalize=True, dropout=0.0):
        super(UNetDown, self).__init__()
        layers = [nn.Conv2d(in_channels, out_channels, 4, stride=2, padding=1, bias=False)]
        if normalize:
            layers.append(nn.BatchNorm2d(out_channels))  # BatchNorm
        layers.append(nn.LeakyReLU(0.2))
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.model(x)

class UNetUp(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super(UNetUp, self).__init__()
        layers = [
            nn.ConvTranspose2d(in_channels, out_channels, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),  # BatchNorm
            nn.ReLU()
        ]
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)
    
    def forward(self, x, skip_input):
        x = self.model(x)
        x = torch.cat((x, skip_input), 1)
        return x

class Generator(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super(Generator, self).__init__()
        
        self.down1 = UNetDown(in_channels, 64, normalize=False)
        self.down2 = UNetDown(64, 128)
        self.down3 = UNetDown(128, 256)
        self.down4 = UNetDown(256, 512, dropout=0.5)
        self.down5 = UNetDown(512, 512, dropout=0.5)
        self.down6 = UNetDown(512, 512, dropout=0.5)
        self.down7 = UNetDown(512, 512, dropout=0.5)
        self.down8 = UNetDown(512, 512, normalize=False, dropout=0.5)
        
        self.up1 = UNetUp(512, 512, dropout=0.5)
        self.up2 = UNetUp(1024, 512, dropout=0.5)
        self.up3 = UNetUp(1024, 512, dropout=0.5)
        self.up4 = UNetUp(1024, 512, dropout=0.5)
        self.up5 = UNetUp(1024, 256)
        self.up6 = UNetUp(512, 128)
        self.up7 = UNetUp(256, 64)
        
        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, out_channels, 4, stride=2, padding=1),
            nn.Tanh()
        )
    
    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        d7 = self.down7(d6)
        d8 = self.down8(d7)
        
        u1 = self.up1(d8, d7)
        u2 = self.up2(u1, d6)
        u3 = self.up3(u2, d5)
        u4 = self.up4(u3, d4)
        u5 = self.up5(u4, d3)
        u6 = self.up6(u5, d2)
        u7 = self.up7(u6, d1)
        
        return self.final(u7)

# ========================================
# LOAD MODELS AND DATABASE
# ========================================
print("\n" + "="*60)
print("LOADING MODELS AND DATABASE")
print("="*60)

# Load Generator Model
generator = None
try:
    generator = Generator().to(config.device)
    checkpoint = torch.load(config.checkpoint_path, map_location=config.device)
    generator.load_state_dict(checkpoint['generator'])
    generator.eval()
    print("✓ Pix2Pix Generator loaded successfully")
except Exception as e:
    print(f"✗ Failed to load generator: {e}")
    print(f"  Make sure checkpoint exists at: {config.checkpoint_path}")

# Load Face Database
face_database = None
database_model = None
criminal_records_df = None

try:
    with open(config.database_path, 'rb') as f:
        database_data = pickle.load(f)
    
    # Handle different database structures
    if 'faces' in database_data:
        face_database = database_data['faces']
        database_model = database_data.get('model', 'Facenet')
    elif 'photos' in database_data:
        # compare1_client.py format: {'photos': {...}, 'models': [...]}
        photo_dict = database_data['photos']
        database_model = database_data.get('models', ['Facenet'])[0] if 'models' in database_data else 'Facenet'
        
        # Convert to list format
        face_database = []
        for photo_path, embeddings in photo_dict.items():
            # embeddings is a dict of {model_name: embedding_array}
            # Use the first available model's embedding
            if embeddings:
                first_model = list(embeddings.keys())[0]
                face_database.append({
                    'path': photo_path,
                    'embedding': embeddings[first_model],
                    'all_embeddings': embeddings  # Keep all for multi-model matching
                })
    else:
        raise ValueError("Unknown database format")
    
    print(f"✓ Face database loaded: {len(face_database)} faces")
    print(f"  Model: {database_model}")
except Exception as e:
    print(f"✗ Failed to load face database: {e}")
    print(f"  Make sure database exists at: {config.database_path}")
    import traceback
    traceback.print_exc()

# Load Criminal Records CSV
try:
    criminal_records_df = pd.read_csv(config.criminal_records_csv)
    print(f"✓ Criminal records CSV loaded: {len(criminal_records_df)} records")
    print(f"  Columns: {list(criminal_records_df.columns)}")
except Exception as e:
    print(f"✗ Failed to load criminal records CSV: {e}")
    print(f"  Make sure CSV exists at: {config.criminal_records_csv}")
    print(f"  WARNING: Will use filenames as identifiers")

print("="*60 + "\n")

# ========================================
# HELPER FUNCTIONS
# ========================================
def preprocess_sketch(image):
    """Preprocess sketch for Pix2Pix model"""
    transform = transforms.Compose([
        transforms.Resize((config.img_size, config.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    image_tensor = transform(image).unsqueeze(0).to(config.device)
    return image_tensor

def postprocess_image(tensor):
    """Convert model output to PIL Image"""
    tensor = tensor * 0.5 + 0.5
    tensor = tensor.squeeze(0).cpu().clamp(0, 1)
    
    image_np = tensor.permute(1, 2, 0).numpy()
    image_np = (image_np * 255).astype(np.uint8)
    image = Image.fromarray(image_np)
    
    return image

def image_to_base64(image):
    """Convert PIL Image to base64 string"""
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/png;base64,{img_str}"

def base64_to_image(base64_string):
    """Convert base64 string to PIL Image"""
    if ',' in base64_string:
        base64_string = base64_string.split(',')[1]
    
    image_data = base64.b64decode(base64_string)
    image = Image.open(io.BytesIO(image_data))
    return image

def save_temp_image(image, filename="temp_photo.png"):
    """Save image temporarily for face recognition"""
    temp_path = os.path.join("temp", filename)
    os.makedirs("temp", exist_ok=True)
    image.save(temp_path)
    return temp_path

def get_criminal_records_from_csv(filename):
    """Look up criminal records in CSV using filename"""
    if criminal_records_df is None:
        return None
    
    try:
        # Extract just the filename without path and extension
        # e.g., "Photos/22102A0041.jpg" -> "22102A0041"
        base_filename = os.path.splitext(os.path.basename(filename))[0].lower()
        print(f"  → Looking up record for: {base_filename}")
        
        # Prepare possible filename variants (handles m/f prefixes)
        variants = [
            base_filename,
            f"m{base_filename}",
            f"f{base_filename}",
            f"{base_filename}.jpg",
            f"{base_filename}.png",
            f"m{base_filename}.jpg",
            f"f{base_filename}.jpg",
            f"m{base_filename}.png",
            f"f{base_filename}.png"
        ]

        # Normalize CSV column for comparison
        photo_col = criminal_records_df['photo_path'].astype(str).str.replace("\\", "/", regex=False).str.lower()

        # Extract base filenames from photo_path for reliable comparison
        photo_basenames = photo_col.apply(lambda x: os.path.splitext(os.path.basename(x))[0])

        # Find matching rows
        matching_rows = criminal_records_df[photo_basenames.isin([v.split('.')[0] for v in variants])]

        if matching_rows.empty:
            print(f"  ✗ No matching record found for {base_filename}")
            return None

        record = matching_rows.iloc[0].to_dict()
        print(f"  ✓ Found record: {record.get('name', base_filename)} ({record.get('photo_path', filename)})")
        return record
        
    except Exception as e:
        print(f"  ✗ Error looking up CSV: {e}")
        return None

def search_face_in_database(photo_path):
    """Search for face in criminal database - Using generated photo"""
    if face_database is None:
        return None, "Database not loaded"
    
    try:
        # Extract face embedding from GENERATED PHOTO (not sketch!)
        print(f"→ Extracting features from GENERATED PHOTO: {photo_path}")
        
        try:
            photo_embedding_objs = DeepFace.represent(
                img_path=photo_path,
                model_name=database_model,
                enforce_detection=False,
                detector_backend='opencv'
            )
        except Exception as deepface_error:
            print(f"✗ DeepFace error: {deepface_error}")
            return None, f"Face extraction failed: {str(deepface_error)}"
        
        if not photo_embedding_objs or len(photo_embedding_objs) == 0:
            return None, "No face detected in generated photo"
        
        photo_embedding = np.array(photo_embedding_objs[0]["embedding"])
        print(f"✓ Generated photo features extracted (dimension: {len(photo_embedding)})")
        
        # Compare with database
        print(f"→ Comparing with {len(face_database)} faces in database...")
        results = []
        
        batch_size = 100
        for i in range(0, len(face_database), batch_size):            
            for face_data in face_database:
                try:
                    distance = cosine(photo_embedding, face_data['embedding'])
                    
                    # Get filename from database
                    path = face_data.get('path', 'Unknown')
                    
                    results.append({
                        'path': path,
                        'distance': distance,
                        'similarity': 1 - distance
                    })
                except Exception as compare_error:
                    print(f"✗ Error comparing with {path}: {compare_error}")
                    continue
            
            processed = min(i + batch_size, len(face_database))
            if processed % 500 == 0 or processed == len(face_database):
                print(f"  → Processed {processed}/{len(face_database)} faces...")
        
        if not results:
            return None, "Could not compare with any faces in database"
        
        # Sort by distance (best matches first)
        results.sort(key=lambda x: x['distance'])
        
        top_matches = results[:config.top_k]

        if not top_matches:
            return None, "No top matches found"

        best_match = top_matches[0]
        
        # Lookup CSV record
        record = get_criminal_records_from_csv(best_match['path'])
        if record is None:
            # Fallback
            return None, "Record not found in CSV"
        
        # Add similarity and confidence
        record['similarity'] = f"{best_match['similarity']*100:.1f}%"
        record['confidence'] = f"{(1 - best_match['distance']/config.threshold)*100:.1f}%"

        return record, None
        
    except Exception as e:
        print(f"✗ Fatal exception in search: {e}")
        import traceback
        traceback.print_exc()
        return None, f"Search failed: {str(e)}"

# ========================================
# API ROUTES
# ========================================

@app.route('/')
def home():
    """Health check"""
    return jsonify({
        "status": "ok",
        "message": "Sketch to Photo Detective API",
        "generator_loaded": generator is not None,
        "database_loaded": face_database is not None,
        "database_size": len(face_database) if face_database else 0
    })

@app.route('/api/generate', methods=['POST'])
def generate_photo():
    """Generate photo from sketch using Pix2Pix"""
    
    if generator is None:
        return jsonify({
            "error": "Generator model not loaded"
        }), 500
    
    if 'sketch' not in request.files:
        return jsonify({
            "error": "No sketch image provided"
        }), 400
    
    file = request.files['sketch']
    
    if file.filename == '':
        return jsonify({
            "error": "Empty filename"
        }), 400
    
    try:
        print(f"\n→ Generating photo from sketch: {file.filename}")
        
        # Load and preprocess sketch
        sketch_image = Image.open(file.stream)
        sketch_tensor = preprocess_sketch(sketch_image)
        
        # Generate photo
        with torch.no_grad():
            generated_tensor = generator(sketch_tensor)
        
        # Postprocess
        generated_image = postprocess_image(generated_tensor)
        
        # Convert to base64
        img_base64 = image_to_base64(generated_image)
        
        print("✓ Photo generated successfully")
        
        return jsonify({
            "success": True,
            "image": img_base64,
            "message": "Photo generated successfully"
        })
    
    except Exception as e:
        print(f"✗ Error: {e}")
        return jsonify({
            "error": f"Generation failed: {str(e)}"
        }), 500

@app.route('/api/check-criminal-records', methods=['POST'])
def check_criminal_records():
    """Search for face in criminal database using sketch file (multi-model voting)"""

    if face_database is None:
        return jsonify({"error": "Criminal database not loaded"}), 500

    sketch_image = None
    temp_path = None
    
    try:
        # Try to get sketch from file upload first
        if 'sketch' in request.files:
            file = request.files['sketch']
            sketch_image = Image.open(file.stream).convert("RGB")
            print(f"→ Received sketch file: {file.filename}")
        
        # Otherwise try to get from JSON (base64)
        elif request.is_json:
            data = request.get_json()
            if 'image' not in data:
                return jsonify({"error": "No image data provided"}), 400
            sketch_image = base64_to_image(data['image'])
            print(f"→ Received sketch as base64")
        
        else:
            return jsonify({"error": "No sketch file or image data provided"}), 400

        # Save temporarily
        temp_path = save_temp_image(sketch_image, filename="temp_sketch.png")
        print(f"→ Temp sketch saved: {temp_path}")

        # Use compare1_client.py logic: multi-model voting
        result, error = search_face_in_database(temp_path)

        # Cleanup
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        if error:
            return jsonify({"found": False, "message": error})

        if not result:
            return jsonify({"found": False, "message": "No criminal records found"})

        # Return the matched criminal record
        record = {
            "criminal_id": result['criminal_id'],
            "name": result['name'],
            "gender": result['gender'],
            "age": result['age'],
            "crime_type": result['crime_type'],
            "ipc_sections": result['ipc_sections'],
            "no_of_crimes": result['no_of_crimes'],
            "location_of_crime": result['location_of_crime'],
            "date_of_last_crime": result['date_of_last_crime'],
            "arrest_status": result['arrest_status'],
            "punishment_duration": result['punishment_duration'],
            "similarity": result['similarity'],
            "confidence": result['confidence']
        }

        return jsonify({"found": True, "record": record})

    except Exception as e:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except:
                pass
        
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Server error: {str(e)}"}), 500


@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Get model and database information"""
    return jsonify({
        "generator": {
            "loaded": generator is not None,
            "type": "Pix2Pix U-Net",
            "input_size": f"{config.img_size}x{config.img_size}",
            "checkpoint": config.checkpoint_path
        },
        "database": {
            "loaded": face_database is not None,
            "size": len(face_database) if face_database else 0,
            "model": database_model if database_model else "Unknown",
            "threshold": config.threshold,
            "path": config.database_path
        },
        "device": str(config.device)
    })

# ========================================
# RUN SERVER
# ========================================
if __name__ == '__main__':
    print("\n" + "="*60)
    print("FLASK SERVER STARTING")
    print("="*60)
    print("\nAPI Endpoints:")
    print("  GET  /                          - Health check")
    print("  POST /api/generate              - Generate photo from sketch")
    print("  POST /api/check-criminal-records - Search criminal database")
    print("  GET  /api/model-info            - Get system information")
    print("\n  Note: Face search may take 10-30 seconds with 1483 faces")
    print("="*60 + "\n")
    
    # Increase timeout for long-running requests
    app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0
    app.config['TIMEOUT'] = 120  # 2 minutes
    
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)