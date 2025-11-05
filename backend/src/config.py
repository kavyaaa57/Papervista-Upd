# src/config.py

# --- Semantic Detection Parameters (S-BERT) ---
SENTENCE_MODEL_NAME = 'stsb-roberta-large' 
SEMANTIC_THRESHOLD = 0.75  # Cosine similarity score (75%)

# --- Lexical Detection Parameters (Fingerprinting/N-Gram) ---
N_GRAM_SIZE = 5            
LEXICAL_THRESHOLD = 0.25  # Jaccard similarity score (50%)

# --- Image Detection Parameters (pHash) ---
IMAGE_HASH_SIZE = 8        
IMAGE_THRESHOLD = 5        # Hamming distance threshold (max difference in bits)

# --- Data Processing Parameters ---
CHUNK_SIZE_SENTENCES = 5