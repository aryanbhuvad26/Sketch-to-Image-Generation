import os
import pickle
import numpy as np
from deepface import DeepFace
from scipy.spatial.distance import cosine, euclidean
from pathlib import Path

class FaceMatchingClient:
    """Client for matching a single sketch to photo database"""
    
    def __init__(self, database_file="face_database_cache1.pkl"):
        """
        Initialize the client by loading the pre-built database
        
        Args:
            database_file: Path to the pickled database file
        """
        self.database_file = database_file
        self.photo_database = None
        self.models = None
        
        # Configuration
        self.MODELS = ["VGG-Face", "Facenet", "Facenet512", "ArcFace", "SFace", "OpenFace"]
        self.DISTANCE_METRICS = ["cosine", "euclidean"]
        self.TOP_K = 10
        self.USE_EXPONENTIAL_WEIGHTING = True
        
        self._load_database()
    
    def _load_database(self):
        """Load the pre-built photo database"""
        if not os.path.exists(self.database_file):
            raise FileNotFoundError(
                f"Database file '{self.database_file}' not found. "
                "Please run the main script first to build the database."
            )
        
        print(f"📂 Loading database: {self.database_file}")
        with open(self.database_file, 'rb') as f:
            database_data = pickle.load(f)
        
        self.photo_database = database_data['photos']
        self.models = database_data.get('models', self.MODELS)
        
        print(f"✅ Loaded {len(self.photo_database)} photos")
        print(f"🧠 Models: {', '.join(self.models)}")
    
    def normalize_embedding(self, embedding):
        """L2 normalize embedding"""
        norm = np.linalg.norm(embedding)
        return embedding / norm if norm > 0 else embedding
    
    def get_embedding(self, img_path, model_name, detector='opencv'):
        """Extract embedding with multiple fallback detectors"""
        detectors = [detector, 'opencv', 'ssd', 'retinaface']
        
        for det in detectors:
            try:
                embedding_objs = DeepFace.represent(
                    img_path=img_path,
                    model_name=model_name,
                    enforce_detection=True,
                    detector_backend=det,
                    align=True
                )
                embedding = np.array(embedding_objs[0]["embedding"])
                return self.normalize_embedding(embedding)
            except:
                continue
        return None
    
    def calculate_distance(self, emb1, emb2, metric):
        """Calculate distance between embeddings"""
        if metric == "cosine":
            return cosine(emb1, emb2)
        elif metric == "euclidean":
            dist = euclidean(emb1, emb2)
            return dist / (1 + dist)
        return cosine(emb1, emb2)
    
    def get_top_k_matches(self, sketch_emb, model, metric, k=10):
        """Get top K matches for a single model+metric combination"""
        matches = []
        for photo_path, photo_embeds in self.photo_database.items():
            if model in photo_embeds:
                distance = self.calculate_distance(sketch_emb, photo_embeds[model], metric)
                matches.append((photo_path, distance))
        
        matches.sort(key=lambda x: x[1])
        return matches[:k]
    
    def extract_id_from_filename(self, filepath):
        """Extract ID by removing last character before extension"""
        filename = os.path.basename(filepath)
        name_without_ext = os.path.splitext(filename)[0]
        return name_without_ext[:-1] if len(name_without_ext) > 0 else name_without_ext
    
    def exponential_weighted_voting(self, all_votes):
        """Advanced voting with exponential decay"""
        if not all_votes:
            return None, None, None, {}
        
        id_scores = {}
        id_best_distance = {}
        id_photo_paths = {}
        id_vote_count = {}
        
        for votes in all_votes:
            for rank, (photo_path, distance) in enumerate(votes):
                person_id = self.extract_id_from_filename(photo_path)
                
                if self.USE_EXPONENTIAL_WEIGHTING:
                    score = 2 ** (len(votes) - rank)
                else:
                    score = len(votes) - rank
                
                if person_id not in id_scores:
                    id_scores[person_id] = 0
                    id_best_distance[person_id] = float('inf')
                    id_photo_paths[person_id] = photo_path
                    id_vote_count[person_id] = 0
                
                id_scores[person_id] += score
                id_vote_count[person_id] += 1
                
                if distance < id_best_distance[person_id]:
                    id_best_distance[person_id] = distance
                    id_photo_paths[person_id] = photo_path
        
        best_id = max(id_scores.items(), key=lambda x: x[1])[0]
        
        # Prepare detailed results
        details = {
            'all_candidates': sorted(
                [(pid, score, id_vote_count[pid], id_best_distance[pid]) 
                 for pid, score in id_scores.items()],
                key=lambda x: x[1],
                reverse=True
            )[:5]  # Top 5 candidates
        }
        
        return best_id, id_best_distance[best_id], id_photo_paths[best_id], details
    
    def match_sketch(self, sketch_path, verbose=True):
        """
        Match a single sketch to the photo database
        
        Args:
            sketch_path: Path to the sketch image
            verbose: Print detailed information
            
        Returns:
            dict: Matching results with keys:
                - matched_id: ID of matched person
                - matched_photo: Path to matched photo
                - confidence: Similarity score (0-1)
                - distance: Distance metric
                - top_candidates: List of top 5 candidates
        """
        if not os.path.exists(sketch_path):
            raise FileNotFoundError(f"Sketch file not found: {sketch_path}")
        
        if verbose:
            print(f"\n🎨 Matching sketch: {os.path.basename(sketch_path)}")
            print("="*70)
        
        # Extract sketch embeddings for all models
        sketch_embeddings = {}
        if verbose:
            print("🧠 Extracting embeddings...")
        
        for model in self.MODELS:
            embedding = self.get_embedding(sketch_path, model)
            if embedding is not None:
                sketch_embeddings[model] = embedding
                if verbose:
                    print(f"   ✅ {model}")
            else:
                if verbose:
                    print(f"   ❌ {model} (failed)")
        
        if not sketch_embeddings:
            return {
                'error': 'No face detected in sketch',
                'matched_id': None,
                'matched_photo': None,
                'confidence': 0,
                'distance': None,
                'top_candidates': []
            }
        
        if verbose:
            print(f"\n🔍 Running {len(sketch_embeddings) * len(self.DISTANCE_METRICS)} voting combinations...")
        
        # Collect top-K matches from each model+metric combination
        all_votes = []
        for model in sketch_embeddings:
            for metric in self.DISTANCE_METRICS:
                top_k_matches = self.get_top_k_matches(
                    sketch_embeddings[model],
                    model,
                    metric,
                    k=self.TOP_K
                )
                if top_k_matches:
                    all_votes.append(top_k_matches)
        
        # Perform weighted voting
        if all_votes:
            matched_id, distance, matched_photo, details = self.exponential_weighted_voting(all_votes)
            
            confidence = 1 - distance if distance else 0
            
            result = {
                'matched_id': matched_id,
                'matched_photo': matched_photo,
                'confidence': confidence,
                'distance': distance,
                'top_candidates': [
                    {
                        'id': pid,
                        'score': score,
                        'votes': votes,
                        'distance': dist
                    }
                    for pid, score, votes, dist in details['all_candidates']
                ]
            }
            
            if verbose:
                print("\n✅ MATCH FOUND!")
                print("="*70)
                print(f"🎯 Matched ID: {matched_id}")
                print(f"📸 Photo: {os.path.basename(matched_photo)}")
                print(f"📊 Confidence: {confidence:.2%}")
                print(f"📏 Distance: {distance:.4f}")
                print(f"\n🏆 Top 5 Candidates:")
                for i, candidate in enumerate(result['top_candidates'], 1):
                    print(f"   {i}. ID={candidate['id']}, "
                          f"Score={candidate['score']}, "
                          f"Votes={candidate['votes']}, "
                          f"Dist={candidate['distance']:.4f}")
            
            return result
        else:
            return {
                'error': 'Matching failed',
                'matched_id': None,
                'matched_photo': None,
                'confidence': 0,
                'distance': None,
                'top_candidates': []
            }


# ============================================================
# USAGE EXAMPLE
# ============================================================

if __name__ == "__main__":
    # Initialize client (loads database)
    client = FaceMatchingClient(database_file="face_database_cache1.pkl")
    
    # HARDCODE YOUR SKETCH PATH HERE
    sketch_path = "D:\Academics\Photos&Sketchs\Sketchs\\22102A0054s.png"  # 👈 CHANGE THIS
    
    # Match the sketch
    result = client.match_sketch(sketch_path, verbose=True)
    
    # Check result
    if result.get('error'):
        print(f"\n❌ Error: {result['error']}")
    else:
        print("\n" + "="*70)
        print("🎉 MATCHING COMPLETE!")
        print("="*70)
        print(f"\nYou can access the results:")
        print(f"  - Matched ID: {result['matched_id']}")
        print(f"  - Photo path: {result['matched_photo']}")
        print(f"  - Confidence: {result['confidence']:.2%}")
        
        # You can also use the result programmatically
        # For example, copy the matched photo somewhere:
        # import shutil
        # shutil.copy(result['matched_photo'], 'output/matched_photo.jpg')