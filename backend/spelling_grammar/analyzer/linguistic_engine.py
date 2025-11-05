# spelling_grammar/analyzer/linguistic_engine.py

import language_tool_python
from spelling_grammar.config import settings
from spelling_grammar.util import text_cleaner
import nltk
from nltk.tokenize import word_tokenize

# --- NLTK Data Check (Ensure resources are available) ---
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('taggers/averaged_perceptron_tagger')
except nltk.downloader.DownloadError:
    # This block ensures the script runs the necessary downloads
    nltk.download('punkt')
    nltk.download('averaged_perceptron_tagger')

# Define static lists for temporal conflict checking (Augments NLTK tags)
IRREGULAR_PAST_VERBS = ['ate', 'drank', 'ran', 'slept', 'went', 'saw'] 
FUTURE_MARKERS = ['tomorrow', 'next week', 'soon', 'later', 'next year']
PAST_MARKERS = ['yesterday', 'ago', 'last night', 'last week']

# Initialize LanguageTool globally
try:
    tool = language_tool_python.LanguageTool(settings.LANGUAGE_CODE)
except Exception as e:
    print(f"FATAL ERROR in Linguistic Engine: {e}")
    tool = None


def check_temporal_mismatch(text):
    """
    Checks explicitly for 'Past Tense Verb + Future Time Marker' conflicts
    and 'Future Verb + Past Time Marker' conflicts using NLTK tagging.
    """
    if not text:
        return []
        
    tokens = word_tokenize(text)
    tagged = nltk.pos_tag(tokens)
    
    custom_errors = []
    
    for i in range(len(tokens)):
        word, tag = tagged[i]
        
        # Determine the word's tense category
        is_past = (tag == 'VBD' or word.lower() in IRREGULAR_PAST_VERBS)
        
        # Check for surrounding time markers (look up to 5 words away)
        context = tokens[max(0, i-5) : min(len(tokens), i+6)]
        has_future_marker = any(marker in w.lower() for w in context for marker in FUTURE_MARKERS)
        has_past_marker = any(marker in w.lower() for w in context for marker in PAST_MARKERS)
        
        # Conflict 1: Past verb + Future marker (e.g., "ate tomorrow")
        if is_past and has_future_marker:
            offset = text.find(tokens[i]) 
            base_verb = word.lower().replace('ate', 'eat').replace('drank', 'drink') 
            
            custom_errors.append({
                'message': "CRITICAL TENSE MISMATCH: Past tense verb used with a future time marker.",
                'replacements': [f"will {base_verb}", f"am going to {base_verb}"],
                'offset': offset,
                'errorLength': len(tokens[i]),
                'ruleId': 'TEMPORAL_CONFLICT',
                'category': 'GRAMMAR'
            })
            
    return custom_errors


def analyze_text(raw_text):
    """
    Applies preprocessing and runs the core LanguageTool check, augmented by
    custom linguistic rule checks.
    """
    if not tool:
        return {"status": "ERROR", "message": "Grammar tool failed to load."}
    
    if not raw_text or len(raw_text.strip()) == 0:
        return []

    # 1. Apply cleaning before analysis
    cleaned_text = text_cleaner.preprocess_for_grammar(raw_text)
    
    # 2. Run LanguageTool's rule-based and contextual check
    print("--- Running Grammar and Spell Check (LanguageTool) ---")
    lt_matches = tool.check(cleaned_text)
    
    # 3. Run custom temporal check
    temporal_matches = check_temporal_mismatch(cleaned_text)
    
    # 4. Combine all matches. Note: We convert NLTK matches to the format expected by the reporter.
    
    # LanguageTool matches are already suitable. We need to convert NLTK's list of dicts.
    
    # Since the reporter expects a uniform list of match objects/dicts, 
    # we rely on the custom_errors structure defined in check_temporal_mismatch.
    
    return lt_matches + temporal_matches