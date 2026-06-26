import os
import pickle
import numpy as np
from deepface import DeepFace
from scipy.spatial.distance import cosine
import pandas as pd

# --- Configuration ---
sketch_path = "D:\Academics\Photos&Sketchs\Sketchs\\22102A0041s.png"  # Your sketch image
database_file = "face_database.pkl"  # The database created by build_database.py
threshold = 0.40  # Distance threshold (0.3-0.6, lower = stricter)
top_k = 10  # Show top K matches

print("="*60)
print("🔍 SEARCHING FACE DATABASE")
print("="*60)

# --- Validation ---
if not os.path.exists(sketch_path):
    print(f"❌ Error: Sketch not found at '{sketch_path}'")
    exit(1)

if not os.path.exists(database_file):
    print(f"❌ Error: Database not found at '{database_file}'")
    print("   Run 'build_database.py' first to create the database")
    exit(1)

# --- Load the database ---
print(f"\n📂 Loading face database from '{database_file}'...")
with open(database_file, 'rb') as f:
    database_data = pickle.load(f)

face_database = database_data['faces']
model_name = database_data['model']

print(f"✅ Loaded {len(face_database)} face embeddings")
print(f"   Model: {model_name}")

# --- Extract sketch embedding ---
print(f"\n🎨 Extracting features from sketch: {sketch_path}...")

try:
    sketch_embedding_objs = DeepFace.represent(
        img_path=sketch_path,
        model_name=model_name,
        enforce_detection=True,
        detector_backend='opencv'
    )
    
    sketch_embedding = np.array(sketch_embedding_objs[0]["embedding"])
    print("✅ Sketch features extracted successfully")
    
except ValueError as e:
    print(f"❌ Error: No face detected in sketch")
    print(f"   • Ensure the sketch contains a clear, recognizable face")
    exit(1)
    
except Exception as e:
    print(f"❌ Error extracting sketch features: {e}")
    exit(1)

# --- Compare with database ---
print(f"\n📊 Comparing sketch with {len(face_database)} faces...")

results = []
for face_data in face_database:
    # Calculate cosine distance
    distance = cosine(sketch_embedding, face_data['embedding'])
    
    results.append({
        'path': face_data['path'],
        'distance': distance,
        'similarity': 1 - distance  # Convert to similarity score
    })

# Sort by distance (lower is better)
results.sort(key=lambda x: x['distance'])

# Filter by threshold
matches = [r for r in results if r['distance'] <= threshold]

# --- Display Results ---
print("\n" + "="*60)
print("🎯 SEARCH RESULTS")
print("="*60)

if not matches:
    print(f"\n❌ No matches found below threshold {threshold}")
    print(f"\n💡 Closest match was:")
    best = results[0]
    print(f"   • {best['path']}")
    print(f"   • Distance: {best['distance']:.4f}")
    print(f"   • Similarity: {best['similarity']*100:.1f}%")
    print(f"\n💡 Try increasing threshold to ~{results[0]['distance'] + 0.05:.2f}")
else:
    print(f"\n✅ Found {len(matches)} match(es) below threshold {threshold}")
    
    # Best match
    best = matches[0]
    print(f"\n🏆 BEST MATCH:")
    print(f"   📁 File: {best['path']}")
    print(f"   📏 Distance: {best['distance']:.4f}")
    print(f"   ✨ Similarity: {best['similarity']*100:.1f}%")
    print(f"   🎯 Confidence: {(1 - best['distance']/threshold)*100:.1f}%")

# Show top K results
print(f"\n📋 Top {min(top_k, len(results))} Results:")
print("-" * 60)

for i, result in enumerate(results[:top_k], 1):
    status = "✅ MATCH" if result['distance'] <= threshold else "❌"
    print(f"\n{i}. {status}")
    print(f"   📁 {result['path']}")
    print(f"   📏 Distance: {result['distance']:.4f}")
    print(f"   ✨ Similarity: {result['similarity']*100:.1f}%")

# --- Save results to CSV ---
output_csv = "search_results.csv"
df = pd.DataFrame(results)
df.to_csv(output_csv, index=False)
print(f"\n💾 Full results saved to: {output_csv}")

# --- Statistics ---
print("\n" + "="*60)
print("📊 STATISTICS")
print("="*60)
print(f"Total faces in database: {len(face_database)}")
print(f"Matches found: {len(matches)}")
print(f"Match rate: {len(matches)/len(face_database)*100:.1f}%")
print(f"Distance range: {results[0]['distance']:.4f} - {results[-1]['distance']:.4f}")
print(f"Threshold used: {threshold}")

print("\n" + "="*60)

# --- Tips ---
print("\n💡 TIPS:")
print("   • Lower distance = better match")
print("   • Adjust threshold if too many/few matches")
print("   • Check 'search_results.csv' for full results")
print("="*60)

# --- Installation ---
# pip install deepface tensorflow scipy pandas