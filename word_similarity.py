"""
NLP Programming Assignment 1: Word Similarity and Semantic Relation Classification
===================================================================================

This module implements:
1. Cosine similarity computation using pre-trained Vietnamese Word2Vec embeddings
2. K-nearest words retrieval
3. Synonym-Antonym classification using Logistic Regression and MLP

Author: NLP Course Student
Date: February 2024

Dependencies:
- numpy
- scikit-learn
"""

import os
import sys
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import precision_recall_fscore_support, classification_report
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION
# =============================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WORD2VEC_PATH = os.path.join(BASE_DIR, "word2vec", "W2V_150.txt")
VISIM_PATH = os.path.join(BASE_DIR, "datasets", "ViSim-400", "Visim-400.txt")
VICON_NOUN_PATH = os.path.join(BASE_DIR, "datasets", "ViCon-400", "400_noun_pairs.txt")
VICON_VERB_PATH = os.path.join(BASE_DIR, "datasets", "ViCon-400", "400_verb_pairs.txt")
VICON_ADJ_PATH = os.path.join(BASE_DIR, "datasets", "ViCon-400", "600_adj_pairs.txt")
ANTONYM_PATH = os.path.join(BASE_DIR, "antonym-synonym set", "Antonym_vietnamese.txt")
SYNONYM_PATH = os.path.join(BASE_DIR, "antonym-synonym set", "Synonym_vietnamese.txt")

# =============================================================================
# TASK 1: WORD2VEC LOADING AND COSINE SIMILARITY
# =============================================================================

class Word2VecModel:
    """
    Handles loading and querying of pre-trained Word2Vec embeddings.
    
    Attributes:
        word_vectors (dict): Mapping from word to numpy vector
        vocab_size (int): Number of words in vocabulary
        vector_dim (int): Dimensionality of word vectors
    """
    
    def __init__(self, filepath=WORD2VEC_PATH):
        """
        Initialize and load Word2Vec embeddings from file.
        
        Args:
            filepath (str): Path to the Word2Vec file
        """
        self.word_vectors = {}
        self.vocab_size = 0
        self.vector_dim = 0
        self._load_embeddings(filepath)
    
    def _load_embeddings(self, filepath):
        """
        Load Word2Vec embeddings from text file.
        
        File format:
        - Line 1: vocabulary size
        - Line 2: vector dimension
        - Remaining lines: word followed by space-separated vector values
        """
        print(f"Loading Word2Vec embeddings from {filepath}...")
        
        with open(filepath, 'r', encoding='utf-8') as f:
            # Read header information
            self.vocab_size = int(f.readline().strip())
            self.vector_dim = int(f.readline().strip())
            
            # Read word vectors
            for line_num, line in enumerate(f, start=3):
                line = line.strip()
                if not line:
                    continue
                
                # Split into word and vector components
                parts = line.split()
                if len(parts) < self.vector_dim + 1:
                    continue
                
                # Handle multi-word expressions (joined by underscore)
                word = parts[0]
                try:
                    vector = np.array([float(x) for x in parts[1:self.vector_dim + 1]])
                    self.word_vectors[word] = vector
                except ValueError:
                    continue
        
        print(f"Loaded {len(self.word_vectors)} word vectors with dimension {self.vector_dim}")
    
    def get_vector(self, word):
        """
        Get the vector representation of a word.
        
        Args:
            word (str): The word to look up
            
        Returns:
            numpy.ndarray or None: Word vector if found, None if OOV
        """
        return self.word_vectors.get(word, None)
    
    def contains(self, word):
        """Check if word is in vocabulary."""
        return word in self.word_vectors
    
    def cosine_similarity(self, word1, word2):
        """Compute cosine similarity (range -1 to 1)."""
        vec1 = self.get_vector(word1)
        vec2 = self.get_vector(word2)
        if vec1 is None or vec2 is None: return None
        
        dot = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0: return 0.0
        return dot / (norm1 * norm2)

    def dot_product(self, word1, word2):
        """Compute Dot Product."""
        vec1 = self.get_vector(word1)
        vec2 = self.get_vector(word2)
        if vec1 is None or vec2 is None: return None
        return np.dot(vec1, vec2)

    def euclidean_distance(self, word1, word2):
        """Compute Euclidean Distance."""
        vec1 = self.get_vector(word1)
        vec2 = self.get_vector(word2)
        if vec1 is None or vec2 is None: return None
        return np.linalg.norm(vec1 - vec2)

    def dice_coefficient(self, word1, word2):
        """
        Compute Generalized Dice Coefficient (for real-valued vectors).
        Formula: 2(A . B) / (||A||^2 + ||B||^2)
        Equivalent to monotonic transformation of Cosine for normalized vectors.
        """
        vec1 = self.get_vector(word1)
        vec2 = self.get_vector(word2)
        if vec1 is None or vec2 is None: return None
        
        dot = np.dot(vec1, vec2)
        norm_sq1 = np.dot(vec1, vec1)
        norm_sq2 = np.dot(vec2, vec2)
        
        if norm_sq1 + norm_sq2 == 0: return 0.0
        return 2 * dot / (norm_sq1 + norm_sq2)

    def jaccard_coefficient(self, word1, word2):
        """
        Compute Generalized Jaccard (Tanimoto) Coefficient.
        Formula: (A . B) / (||A||^2 + ||B||^2 - A . B)
        """
        vec1 = self.get_vector(word1)
        vec2 = self.get_vector(word2)
        if vec1 is None or vec2 is None: return None
        
        dot = np.dot(vec1, vec2)
        norm_sq1 = np.dot(vec1, vec1)
        norm_sq2 = np.dot(vec2, vec2)
        
        denominator = norm_sq1 + norm_sq2 - dot
        if denominator == 0: return 0.0
        return dot / denominator


def evaluate_on_visim(model, visim_path=VISIM_PATH):
    """
    Evaluate multiple similarity/distance measures on ViSim-400.
    """
    print("\n" + "="*60)
    print("TASK 1: EVALUATING MULTIPLE METRICS ON VISIM-400")
    print("="*60)
    
    # Store results for each metric
    metrics = {
        'Cosine Similarity': {'func': model.cosine_similarity, 'scores': []},
        'Dot Product':       {'func': model.dot_product,       'scores': []},
        'Euclidean Dist':    {'func': model.euclidean_distance, 'scores': []},
        'Dice Coeff':        {'func': model.dice_coefficient,  'scores': []},
        'Jaccard Coeff':     {'func': model.jaccard_coefficient, 'scores': []}
    }
    
    human_scores = []
    oov_count = 0
    total_pairs = 0
    
    with open(visim_path, 'r', encoding='utf-8') as f:
        next(f) # Skip header
        for line in f:
            line = line.strip()
            if not line: continue
            
            parts = line.split('\t')
            if len(parts) < 5: continue
            
            total_pairs += 1
            word1, word2 = parts[0], parts[1]
            human_sim = float(parts[4])  # Sim2
            
            # Check OOV first
            if not model.contains(word1) or not model.contains(word2):
                oov_count += 1
                continue
            
            human_scores.append(human_sim)
            
            # Compute all metrics
            for name, data in metrics.items():
                val = data['func'](word1, word2)
                data['scores'].append(val)
    
    print(f"\nTotal pairs: {total_pairs}")
    print(f"Evaluated pairs: {len(human_scores)}")
    print(f"OOV pairs: {oov_count}")
    
    results = {}
    print(f"\n{'-'*85}")
    print(f"{'Metric':<20} | {'Pearson r':<12} {'p-value':<10} | {'Spearman ρ':<12} {'p-value':<10}")
    print(f"{'-'*85}")
    
    human_arr = np.array(human_scores)
    
    for name, data in metrics.items():
        if not data['scores']:
            continue
            
        scores_arr = np.array(data['scores'])
        
        p_r, p_p = pearsonr(human_arr, scores_arr)
        s_r, s_p = spearmanr(human_arr, scores_arr)
        
        # Invert correlation sign for distance metrics to make them comparable to similarity
        # (Euclidean Distance: lower is better, Human Similarity: higher is better)
        # So we expect negative correlation for Euclidean. 
        # For clarity, I will leave the sign as calculated but note it.
        
        print(f"{name:<20} | {p_r:>10.4f}   {p_p:>8.1e}   | {s_r:>10.4f}   {s_p:>8.1e}")
        
        results[name] = {'pearson': (p_r, p_p), 'spearman': (s_r, s_p)}
        
    return results


# =============================================================================
# TASK 2: K-NEAREST WORDS
# =============================================================================

def find_k_nearest(model, query_word, k=10):
    """
    Find the k most similar words to a given query word.
    
    Args:
        model: Word2VecModel instance
        query_word (str): The word to find neighbors for
        k (int): Number of nearest neighbors to return
        
    Returns:
        list: List of (word, similarity) tuples, or None if query is OOV
    """
    query_vec = model.get_vector(query_word)
    
    if query_vec is None:
        print(f"[OOV] Word '{query_word}' not found in vocabulary.")
        return None
    
    # Compute similarities with all words
    similarities = []
    
    for word, vec in model.word_vectors.items():
        if word == query_word:
            continue
        
        # Calculate cosine similarity
        dot_product = np.dot(query_vec, vec)
        norm_q = np.linalg.norm(query_vec)
        norm_v = np.linalg.norm(vec)
        
        if norm_q > 0 and norm_v > 0:
            sim = dot_product / (norm_q * norm_v)
            similarities.append((word, sim))
    
    # Sort by similarity (descending)
    similarities.sort(key=lambda x: x[1], reverse=True)
    
    return similarities[:k]


def demonstrate_knn(model):
    """
    Demonstrate k-nearest neighbor functionality with sample words.
    """
    print("\n" + "="*60)
    print("TASK 2: K-NEAREST WORDS DEMONSTRATION")
    print("="*60)
    
    test_words = ["sinh_viên", "học", "yêu", "Hà_Nội", "unknown_word_xyz"]
    
    for word in test_words:
        print(f"\n--- Top 10 nearest words to '{word}' ---")
        neighbors = find_k_nearest(model, word, k=10)
        
        if neighbors:
            for i, (neighbor, sim) in enumerate(neighbors, 1):
                print(f"  {i:2d}. {neighbor:20s} (similarity: {sim:.4f})")
        else:
            print("  [Could not find neighbors - word not in vocabulary]")


# =============================================================================
# TASK 3: SYNONYM-ANTONYM CLASSIFICATION
# =============================================================================

def load_training_data(antonym_path=ANTONYM_PATH, synonym_path=SYNONYM_PATH):
    """
    Load synonym and antonym pairs from training files.
    
    Args:
        antonym_path (str): Path to antonym pairs file
        synonym_path (str): Path to synonym pairs file
        
    Returns:
        tuple: (pairs list, labels list) where label 1=synonym, 0=antonym
    """
    pairs = []
    labels = []
    
    # Load antonyms (label = 0)
    with open(antonym_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                pairs.append((parts[0], parts[1]))
                labels.append(0)  # Antonym
    
    # Load synonyms (label = 1)
    with open(synonym_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                pairs.append((parts[0], parts[1]))
                labels.append(1)  # Synonym
    
    return pairs, labels


def load_test_data():
    """
    Load ViCon-400 test data (noun, verb, adjective pairs).
    
    Returns:
        tuple: (pairs list, labels list) where label 1=SYN, 0=ANT
    """
    pairs = []
    labels = []
    
    for filepath in [VICON_NOUN_PATH, VICON_VERB_PATH, VICON_ADJ_PATH]:
        with open(filepath, 'r', encoding='utf-8') as f:
            # Skip header
            next(f)
            
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 3:
                    word1, word2, relation = parts[0], parts[1], parts[2]
                    pairs.append((word1, word2))
                    labels.append(1 if relation == 'SYN' else 0)
    
    return pairs, labels


def extract_features(model, pairs, feature_type='combined'):
    """
    Extract feature vectors for word pairs.
    
    Feature types:
    - 'concat': Concatenation [vec1; vec2] (300 dims)
    - 'diff': Vector difference vec1 - vec2 (150 dims)
    - 'hadamard': Element-wise product vec1 * vec2 (150 dims)
    - 'combined': All features + cosine similarity (601 dims)
    
    Args:
        model: Word2VecModel instance
        pairs: List of (word1, word2) tuples
        feature_type: Type of features to extract
        
    Returns:
        tuple: (feature matrix, valid indices)
    """
    features = []
    valid_indices = []
    
    for i, (word1, word2) in enumerate(pairs):
        vec1 = model.get_vector(word1)
        vec2 = model.get_vector(word2)
        
        if vec1 is None or vec2 is None:
            continue
        
        valid_indices.append(i)
        
        if feature_type == 'concat':
            feat = np.concatenate([vec1, vec2])
        elif feature_type == 'diff':
            feat = vec1 - vec2
        elif feature_type == 'hadamard':
            feat = vec1 * vec2
        elif feature_type == 'combined':
            concat = np.concatenate([vec1, vec2])
            diff = vec1 - vec2
            hadamard = vec1 * vec2
            cos_sim = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
            feat = np.concatenate([concat, diff, hadamard, [cos_sim]])
        else:
            raise ValueError(f"Unknown feature type: {feature_type}")
        
        features.append(feat)
    
    return np.array(features), valid_indices


def train_and_evaluate_classifiers(model):
    """
    Train and evaluate synonym-antonym classifiers.
    
    Trains Logistic Regression and MLP classifiers on the antonym-synonym
    training set and evaluates on ViCon-400.
    """
    print("\n" + "="*60)
    print("TASK 3: SYNONYM-ANTONYM CLASSIFICATION")
    print("="*60)
    
    # Load data
    print("\n--- Loading Training Data ---")
    train_pairs, train_labels = load_training_data()
    print(f"Total training pairs: {len(train_pairs)}")
    print(f"  Synonyms: {sum(train_labels)}")
    print(f"  Antonyms: {len(train_labels) - sum(train_labels)}")
    
    print("\n--- Loading Test Data (ViCon-400) ---")
    test_pairs, test_labels = load_test_data()
    print(f"Total test pairs: {len(test_pairs)}")
    print(f"  Synonyms: {sum(test_labels)}")
    print(f"  Antonyms: {len(test_labels) - sum(test_labels)}")
    
    # Extract features
    print("\n--- Extracting Features (Combined: concat + diff + hadamard + cosine) ---")
    X_train, train_valid = extract_features(model, train_pairs, 'combined')
    y_train = np.array([train_labels[i] for i in train_valid])
    
    X_test, test_valid = extract_features(model, test_pairs, 'combined')
    y_test = np.array([test_labels[i] for i in test_valid])
    
    print(f"Training samples after OOV filtering: {len(X_train)}")
    print(f"Test samples after OOV filtering: {len(X_test)}")
    print(f"Feature dimension: {X_train.shape[1]}")
    
    # Train and evaluate classifiers
    classifiers = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'MLP (2 hidden layers)': MLPClassifier(
            hidden_layer_sizes=(256, 128),
            max_iter=500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1
        )
    }
    
    results = {}
    
    for name, clf in classifiers.items():
        print(f"\n{'='*60}")
        print(f"Training {name}...")
        
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        
        # Calculate metrics
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average='weighted'
        )
        
        # Per-class metrics
        precision_pc, recall_pc, f1_pc, support = precision_recall_fscore_support(
            y_test, y_pred, average=None, labels=[0, 1]
        )
        
        print(f"\n--- {name} Results ---")
        print(f"\nOverall Metrics (Weighted):")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        
        print(f"\nPer-Class Metrics:")
        print(f"  {'Class':<10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}")
        print(f"  {'-'*50}")
        print(f"  {'Antonym':<10} {precision_pc[0]:>10.4f} {recall_pc[0]:>10.4f} {f1_pc[0]:>10.4f} {support[0]:>10}")
        print(f"  {'Synonym':<10} {precision_pc[1]:>10.4f} {recall_pc[1]:>10.4f} {f1_pc[1]:>10.4f} {support[1]:>10}")
        
        results[name] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'per_class': {
                'antonym': {'precision': precision_pc[0], 'recall': recall_pc[0], 'f1': f1_pc[0]},
                'synonym': {'precision': precision_pc[1], 'recall': recall_pc[1], 'f1': f1_pc[1]}
            }
        }
    
    return results


# =============================================================================
# MAIN EXECUTION
# =============================================================================

class TeeLogger:
    """Writes to both stdout and a file."""
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, 'w', encoding='utf-8')
    
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
    
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    
    def close(self):
        self.log.close()

def main():
    """
    Main function to run all tasks.
    """
    # Redirect stdout to also write to a file
    import sys
    original_stdout = sys.stdout
    logger = TeeLogger("assignment_results.txt")
    sys.stdout = logger

    try:
        print("="*60)
        print("NLP PROGRAMMING ASSIGNMENT 1")
        print("Word Similarity and Semantic Relation Classification")
        print("="*60)
        
        # Load Word2Vec model
        model = Word2VecModel()
        
        # Task 1: Cosine Similarity Evaluation
        visim_results = evaluate_on_visim(model)
        
        # Task 2: K-Nearest Words
        demonstrate_knn(model)
        
        # Task 3: Synonym-Antonym Classification
        classification_results = train_and_evaluate_classifiers(model)
        
        # Summary
        print("\n" + "="*60)
        print("SUMMARY OF RESULTS")
        print("="*60)
        
        print("\n--- Task 1: Word Similarity (ViSim-400) ---")
        for metric_name, scores in visim_results.items():
            print(f"{metric_name:<20}: Pearson r = {scores['pearson'][0]:.4f}, Spearman ρ = {scores['spearman'][0]:.4f}")
        
        print("\n--- Task 3: Classification Results (Best = MLP) ---")
        for name, metrics in classification_results.items():
            print(f"\n{name}:")
            print(f"  Weighted F1: {metrics['f1']:.4f}")
        
        print("\n" + "="*60)
        print("TECHNICAL NOTES")
        print("="*60)
        print("""
1. Cosine Similarity Findings:
   - Moderate positive correlation with human judgments
   - Word2Vec captures semantic similarity reasonably well
   - Some OOV words affected evaluation coverage

2. Feature Engineering for Classification:
   - Combined features (601 dims) include:
     * Concatenation (300 dims): Preserves individual word semantics
     * Difference (150 dims): Captures semantic relationship direction
     * Hadamard product (150 dims): Element-wise interaction
     * Cosine similarity (1 dim): Scalar similarity measure
   
3. MLP typically outperforms Logistic Regression due to:
   - Non-linear decision boundaries
   - Better handling of high-dimensional features
   
4. Observed Limitations:
   - OOV words reduce evaluation coverage
   - Antonyms often share similar contexts, making distinction harder
   - Dataset imbalance (more synonyms in training data)
""")
    finally:
        # Restore stdout and close file
        sys.stdout = original_stdout
        logger.close()
        print("\n[INFO] Results have been saved to 'assignment_results.txt'")


if __name__ == "__main__":
    main()
