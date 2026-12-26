"""
Feature Extraction for AI-Generated Text Detection
Extracts linguistic features matching the notebook specifications
"""

import pandas as pd
import numpy as np
import re
import string
import gzip
from collections import Counter
from scipy.stats import entropy
import warnings
warnings.filterwarnings('ignore')

import spacy
import textstat
from textblob import TextBlob

# Initialize spacy with blank model + sentencizer
nlp = spacy.load("en_core_web_sm")
nlp.add_pipe('sentencizer')

# Since en_core_web_sm is unavailable, we'll use a tagger approach
# For POS tagging, we'll use a simpler approach with TextBlob
print("✅ NLP pipeline initialized (using blank spacy + TextBlob for POS)")

# ========== HELPER FUNCTIONS ==========

def vocabSize(sentence):
    """Calculate vocabulary size (unique tokens)"""
    doc = nlp(sentence.lower())
    tokens = set([token.text for token in doc if not token.is_punct])
    return len(tokens)

def sentence_complexity(sentence):
    """Calculate composite sentence complexity score"""
    try:
        flesch_score = textstat.flesch_reading_ease(sentence)
        fk_grade_level = textstat.flesch_kincaid_grade(sentence)
        gunning_fog = textstat.gunning_fog(sentence)
        smog_index = textstat.smog_index(sentence)
        composite_score = (flesch_score * 0.2 + fk_grade_level * 0.3 + 
                         gunning_fog * 0.3 + smog_index * 0.2)
        return composite_score
    except:
        return 0

def punctuation_count(paragraph):
    """Count total punctuation marks"""
    total = sum(1 for char in paragraph if char in string.punctuation)
    return total

def sentence_length_difference(paragraph):
    """Calculate difference between longest and shortest sentence"""
    sentences = re.split(r'[.!?]', paragraph)
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return 0
    sentence_lengths = [len(s.split()) for s in sentences]
    return max(sentence_lengths) - min(sentence_lengths) if sentence_lengths else 0

def type_token_ratio(text):
    """Calculate Type-Token Ratio for vocabulary diversity"""
    words = text.split()
    if len(words) == 0:
        return 0
    unique_words = set(words)
    return len(unique_words) / len(words)

def count_discourse_markers(text):
    """Count discourse markers"""
    discourse_markers = ["however", "therefore", "although", "nevertheless", "hence"]
    return sum(text.lower().count(marker) for marker in discourse_markers)

def word_entropy(text):
    """Calculate word entropy"""
    words = [w.lower() for w in text.split() if w.isalpha()]
    if not words:
        return 0
    freqs = list(Counter(words).values())
    return entropy(freqs) if freqs else 0

def flesch_reading_ease(text):
    """Calculate Flesch reading ease score"""
    try:
        return textstat.flesch_reading_ease(text)
    except:
        return 0

def gzip_ratio(text):
    """Calculate compression ratio"""
    if len(text) == 0:
        return 0
    compressed = len(gzip.compress(text.encode('utf-8')))
    return compressed / len(text)

def negation_frequency(text):
    """Calculate frequency of negation words"""
    negation_words = ["not", "no", "never", "none", "n't", "neither", "nobody", "nothing"]
    words = [w.lower() for w in text.split() if w.isalpha()]
    if not words:
        return 0
    negations = sum(1 for w in words if w in negation_words or "n't" in w)
    return negations / (len(words) + 1e-5)

def question_statement_ratio(text):
    """Calculate ratio of questions to statements"""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    if not sentences:
        return 0
    question_count = sum(1 for s in sentences if s.strip().endswith("?"))
    statement_count = sum(1 for s in sentences if s.strip().endswith("."))
    return question_count / (statement_count + 1e-5)

def clause_to_sentence_ratio(text):
    """Estimate clause to sentence ratio using conjunctions and relative pronouns"""
    sentences = re.split(r'[.!?]', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return 0
    
    clause_markers = ["which", "that", "who", "whom", "whose", "where", "when", 
                      "while", "although", "because", "since", "if", "unless",
                      "after", "before", "until", "as"]
    words = text.lower().split()
    clause_count = sum(1 for w in words if w in clause_markers)
    return clause_count / len(sentences)

def modal_verb_frequency(text):
    """Calculate frequency of modal verbs"""
    modals = {"can", "could", "may", "might", "shall", "should", "will", "would", "must"}
    words = [w.lower() for w in text.split() if w.isalpha()]
    if not words:
        return 0
    modal_count = sum(1 for w in words if w in modals)
    return modal_count / (len(words) + 1e-5)

def pronoun_ratio(text):
    """Calculate ratio of pronouns"""
    pronouns = {"i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves",
                "you", "your", "yours", "yourself", "yourselves", "he", "him", "his", "himself",
                "she", "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
                "theirs", "themselves", "who", "whom", "whose", "which", "that"}
    words = [w.lower() for w in text.split() if w.isalpha()]
    if not words:
        return 0
    pronoun_count = sum(1 for w in words if w in pronouns)
    return pronoun_count / (len(words) + 1e-5)

def pos_diversity(text):
    """Calculate POS tag diversity using TextBlob"""
    try:
        blob = TextBlob(text)
        pos_tags = [tag for word, tag in blob.tags]
        if not pos_tags:
            return 0
        counts = Counter(pos_tags)
        return entropy(list(counts.values())) if counts else 0
    except:
        return 0

def hapax_legomena_ratio(text):
    """Calculate ratio of words that appear only once"""
    words = [w.lower() for w in text.split() if w.isalpha()]
    if not words:
        return 0
    freqs = Counter(words)
    hapax = sum(1 for w, f in freqs.items() if f == 1)
    return hapax / len(freqs) if freqs else 0

def get_pos_counts(text):
    """Get POS tag counts using TextBlob"""
    try:
        blob = TextBlob(text)
        pos_count_dict = {}
        for word, tag in blob.tags:
            pos_count_dict[tag] = pos_count_dict.get(tag, 0) + 1
        return pos_count_dict
    except:
        return {}

def get_stopword_count(text):
    """Count stopwords"""
    stopwords = {'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 
                 "you're", "you've", "you'll", "you'd", 'your', 'yours', 'yourself',
                 'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her',
                 'hers', 'herself', 'it', "it's", 'its', 'itself', 'they', 'them',
                 'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom',
                 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are',
                 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had',
                 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and',
                 'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of', 'at',
                 'by', 'for', 'with', 'about', 'against', 'between', 'into',
                 'through', 'during', 'before', 'after', 'above', 'below', 'to',
                 'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under',
                 'again', 'further', 'then', 'once', 'here', 'there', 'when',
                 'where', 'why', 'how', 'all', 'each', 'few', 'more', 'most',
                 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own',
                 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will',
                 'just', 'don', "don't", 'should', "should've", 'now', 'd', 'll',
                 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn',
                 "couldn't", 'didn', "didn't", 'doesn', "doesn't", 'hadn',
                 "hadn't", 'hasn', "hasn't", 'haven', "haven't", 'isn', "isn't",
                 'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn',
                 "needn't", 'shan', "shan't", 'shouldn', "shouldn't", 'wasn',
                 "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't"}
    words = text.lower().split()
    return len([w for w in words if w in stopwords])


# ========== MAIN EXTRACTION FUNCTION ==========

def extract_features(df, text_column='text'):
    """Extract all features from dataframe"""
    
    print(f"\n📊 Extracting features from {len(df)} samples...")
    
    # Basic counts
    print("  → Basic counts (character, word, sentence, paragraph)...")
    df['character_count'] = df[text_column].str.len()
    df['word_count'] = df[text_column].apply(lambda x: len(str(x).split()))
    df['sentence_count'] = df[text_column].apply(lambda x: len(re.split(r'[.!?]', str(x).strip())) - 1)
    df['paragraph_count'] = df[text_column].apply(lambda x: len(str(x).split("\n")))
    
    # Stopword and unique word counts
    print("  → Stopword and unique word counts...")
    df['stopword_count'] = df[text_column].apply(get_stopword_count)
    df['unique_word_count'] = df[text_column].apply(lambda x: len(set(str(x).split())))
    
    # POS counts (stored as dict, can be expanded later)
    print("  → POS tag counts...")
    df['pos_counts'] = df[text_column].apply(get_pos_counts)
    
    # Sentiment
    print("  → Sentiment analysis...")
    df['sentiment_polarity'] = df[text_column].apply(lambda x: TextBlob(str(x)).sentiment.polarity)
    df['sentiment_subjectivity'] = df[text_column].apply(lambda x: TextBlob(str(x)).sentiment.subjectivity)
    
    # Discourse markers
    print("  → Discourse marker count...")
    df['discourse_marker_count'] = df[text_column].apply(count_discourse_markers)
    
    # Vocabulary and complexity
    print("  → Vocabulary size and sentence complexity...")
    df['vocab_size'] = df[text_column].apply(vocabSize)
    df['sentence_complexity'] = df[text_column].apply(sentence_complexity)
    
    # Punctuation and sentence length
    print("  → Punctuation and sentence length difference...")
    df['punctuation_count'] = df[text_column].apply(punctuation_count)
    df['sentence_length_difference'] = df[text_column].apply(sentence_length_difference)
    
    # Type-token ratio
    print("  → Type-token ratio...")
    df['type_token_ratio'] = df[text_column].apply(type_token_ratio)
    
    # Entropy and readability
    print("  → Word entropy and readability...")
    df['word_entropy'] = df[text_column].apply(word_entropy)
    df['flesch_reading_ease'] = df[text_column].apply(flesch_reading_ease)
    df['gzip_ratio'] = df[text_column].apply(gzip_ratio)
    
    # Syntactic features
    print("  → Syntactic features (negation, questions, clauses, modals, pronouns)...")
    df['negation_freq'] = df[text_column].apply(negation_frequency)
    df['question_stmt_ratio'] = df[text_column].apply(question_statement_ratio)
    df['clause_sentence_ratio'] = df[text_column].apply(clause_to_sentence_ratio)
    df['modal_freq'] = df[text_column].apply(modal_verb_frequency)
    df['pronoun_ratio'] = df[text_column].apply(pronoun_ratio)
    
    # POS diversity and hapax ratio
    print("  → POS diversity and hapax legomena ratio...")
    df['pos_diversity'] = df[text_column].apply(pos_diversity)
    df['hapax_ratio'] = df[text_column].apply(hapax_legomena_ratio)
    
    print("✅ Feature extraction complete!")
    return df


# ========== MAIN EXECUTION ==========

if __name__ == "__main__":
    # Load data
    INPUT_PATH = "/Users/shushanta/Downloads/XAI-main 6/datasets/new model responses/new_data.csv"
    OUTPUT_PATH = "/Users/shushanta/Downloads/XAI-main 6/test/new_data_features.csv"
    
    print(f"Loading data from {INPUT_PATH}...")
    df = pd.read_csv(INPUT_PATH)
    print(f"✅ Loaded {len(df)} samples")
    
    # Extract features
    df_features = extract_features(df)
    
    # Display feature columns
    feature_cols = [col for col in df_features.columns if col not in ['text', 'label', 'pos_counts']]
    print(f"\n📋 Extracted {len(feature_cols)} numerical features:")
    for i, col in enumerate(feature_cols, 1):
        print(f"   {i:2d}. {col}")
    
    # Save with features
    df_features.to_csv(OUTPUT_PATH, index=False)
    print(f"\n✅ Saved features to: {OUTPUT_PATH}")
    
    # Also save a version without text and pos_counts for model input
    # OUTPUT_PATH_CLEAN = "test/new_data_features_clean.csv"
    # df_clean = df_features.drop(columns=['text', 'pos_counts'], errors='ignore')
    # df_clean.to_csv(OUTPUT_PATH_CLEAN, index=False)
    # print(f"✅ Saved clean features (no text) to: {OUTPUT_PATH_CLEAN}")
    
    # Show sample statistics
    # print("\n📊 Feature Statistics (sample):")
    # numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    # print(df_clean[numeric_cols].describe().T[['mean', 'std', 'min', 'max']].to_string())