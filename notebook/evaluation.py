# %% [code] {"execution":{"iopub.status.busy":"2026-02-04T10:41:16.939247Z","iopub.execute_input":"2026-02-04T10:41:16.939740Z","iopub.status.idle":"2026-02-04T10:41:18.632589Z","shell.execute_reply.started":"2026-02-04T10:41:16.939686Z","shell.execute_reply":"2026-02-04T10:41:18.631642Z"}}
import pandas as pd
import numpy as np

train_df = pd.read_csv('/Users/shushanta/Downloads/coling_train (1).csv')
test_df = pd.read_csv('/Users/shushanta/Downloads/coling_test.csv')


# %% [code]
train_df.head()

# %% [code]
train_df.columns

# %% [code]
FEATURES = ['character_count', 'word_count', 'paragraph_count', 'stopword_count',
       'unique_word_count', 'sentiment_subjectivity', 'discourse_marker_count',
       'sentence_complexity', 'punctuation_count',
       'sentence_length_difference', 'type_token_ratio', 'word_entropy',
       'flesch_reading_ease', 'gzip_ratio', 'question_stmt_ratio',
       'clause_sentence_ratio', 'modal_freq', 'pronoun_ratio', 'pos_diversity',
       'hapax_ratio', 'sentence_length_variation', 'repetition_rate',
       'specificity_score', 'figurative_language_score',
       'paragraph_coherence_consistency', 'transition_variety_score',
       'grammatical_mistakes', 'pos_2gram_variety', 'pos_3gram_variety',
       'pos_4gram_variety'
]
TARGET = 'label'

print(len(FEATURES))

# %% [code]
# 'character_count', 'word_count', 'sentence_count', 'paragraph_count',
#        'stopword_count', 'unique_word_count', 'sentiment_subjectivity',
#        'vocab_size', 'punctuation_count', 'sentence_length_difference',
#        'type_token_ratio', 'word_entropy', 'flesch_reading_ease', 'gzip_ratio',
#        'negation_freq', 'question_stmt_ratio', 'clause_sentence_ratio',
#        'pronoun_ratio', 'hapax_ratio', 'sentence_length_variation',
#        'repetition_rate', 'personal_voice_score', 'specificity_score',
#        'paragraph_coherence_consistency', 'predictability_score',
#        'hedge_uncertainty_score', 'grammatical_mistakes', 'pos_2gram_variety',
#        'pos_3gram_variety', 'pos_4gram_variety'


# %% [code]
X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]

# %% [code]
X_train.info()

# %% [code]


# %% [code]
from xgboost import XGBClassifier
import pandas as pd
import numpy as np
# from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import re
import joblib
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

# %% [code]
from nltk.tokenize import sent_tokenize
from collections import Counter
import spacy
import re
from textblob import Word
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter
import math

nlp = spacy.load("en_core_web_sm")

def sentence_length_variation(text):
    sentences = sent_tokenize(text)
    lengths = [len(s.split()) for s in sentences if len(s.split()) > 0]

    if len(lengths) < 2:
        return 0.0  

    return np.std(lengths)   # Standard deviation

def repetition_rate(text):
    words = [w.lower() for w in text.split()]
    bigrams = [(words[i], words[i+1]) for i in range(len(words)-1)]
    if len(bigrams) == 0:
        return 0

    counts = Counter(bigrams)
    repeated = sum(1 for bg, c in counts.items() if c > 1)

    return repeated / len(bigrams)

def personal_voice_score(text):
    personal_pronouns = {"i", "me", "my", "mine", "we", "us", "our", "ours"}
    words = [w.lower() for w in text.split()]
    count = sum(1 for w in words if w in personal_pronouns)
    if len(words) == 0:
        return 0
    return count / len(words)

def emotion_variation(text):
    sentences = sent_tokenize(text)
    if len(sentences) < 2:
        return 0

    sentiments = [TextBlob(s).sentiment.polarity for s in sentences]
    diffs = [abs(sentiments[i] - sentiments[i+1]) for i in range(len(sentiments)-1)]

    return np.mean(diffs)


def specificity_score(text):
    doc = nlp(text)
    concrete_tags = {"NOUN", "PROPN", "NUM"}  
    concrete_count = sum(1 for token in doc if token.pos_ in concrete_tags)
    if len(doc) == 0:
        return 0
    return concrete_count / len(doc)


def imperfection_score(text):
    words = [w for w in re.findall(r"\b\w+\b", text)]
    if len(words) == 0:
        return 0

    misspelled = sum(1 for w in words if Word(w).correct().lower() != w.lower())
    return misspelled / len(words)

figurative_markers = [
    "like", "as if", "as though", "metaphor", "symbolic", 
    "resembles", "reminds me of", "figurative"
]

def figurative_language_score(text):
    t = text.lower()
    count = sum(t.count(m) for m in figurative_markers)
    return count

def paragraph_coherence_consistency(text):
    paragraphs = [p.strip() for p in text.split("\n") if len(p.strip()) > 0]

    if len(paragraphs) < 2:
        return 0

    vec = TfidfVectorizer().fit_transform(paragraphs)
    sims = []

    for i in range(len(paragraphs)-1):
        sim = cosine_similarity(vec[i], vec[i+1])[0][0]
        sims.append(sim)

    return np.mean(sims)


def predictability_score(text):
    words = [w.lower() for w in text.split()]
    counts = Counter(words)
    total = len(words)
    if total == 0:
        return 0

    probs = [counts[w]/total for w in words]
    surprise = [-math.log(p) for p in probs]

    return np.mean(surprise)

hedge_words = {
    "maybe", "perhaps", "sort of", "kind of", "i guess", 
    "probably", "possibly", "apparently", "roughly"
}

def hedge_uncertainty_score(text):
    t = text.lower()
    count = sum(t.count(hw) for hw in hedge_words)
    return count

transitions = [
    "however", "therefore", "meanwhile", "moreover", "furthermore",
    "in contrast", "on the other hand", "overall", "in summary"
]

def transition_variety_score(text):
    t = text.lower()
    count = sum(t.count(word) for word in transitions)
    return count

# %% [code]
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Define models to train
models = {
    'XGB': XGBClassifier(base_score=0.5,eval_metric='logloss', random_state=47),
    'Random Forest': RandomForestClassifier(random_state=47),
    'Logistic Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(random_state=47))
    ]),
    'SVM': Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', SVC(probability=True, random_state=47))
    ]),    
}

results = []
PAN_preds = {}

for model_name, model in models.items():
    print(f"Training {model_name}...")
    
    # Train the model
    model.fit(X_train, y_train)

    # Predict on test data
    y_pred = model.predict(X_test)
    PAN_preds[model_name] = y_pred
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    # Save the model using joblib
    joblib.dump(model, f"{model_name.replace(' ', '_')}_model.joblib")

    results.append({
        'Model': model_name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1 Score': f1
    })

results_df = pd.DataFrame(results)
print(results_df)

# %% [code]
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

plt.switch_backend('agg')

# Get predictions
pan_xgb_preds = models['XGB'].predict(X_test)

# Compute confusion matrix
cm = confusion_matrix(y_test, pan_xgb_preds, labels=[0,1])

# Plot confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Human (0)', 'AI (1)'])
fig, ax = plt.subplots(figsize=(3, 3))
disp.plot(cmap='Blues', ax=ax)
plt.title("Confusion Matrix: XGB on PAN CLEF Dataset")
plt.show()


# %% [code]


# %% [code]
import xgboost as xgb
import matplotlib.pyplot as plt

plt.rcParams["figure.dpi"] = 160      
fig, ax = plt.subplots(figsize=(15, 12))

xgb.plot_importance(
    models['XGB'],
    max_num_features=100,
    importance_type="gain",
    ax=ax,
    show_values=False,                
    grid=False
)

ax.set_title("XGB Feature Importances", fontsize=18)
ax.tick_params(axis="both", labelsize=12)
fig.tight_layout()
plt.show()

# %% [code]
importance_df = pd.DataFrame({
    'feature': X_train.columns,
    'importance': models['XGB'].feature_importances_
}).sort_values(by='importance', ascending=False)

# %% [code]
importance_df 

# %% [code]
models

# %% [code]



import xgboost as xgb
import shap



# Use SHAP's generic Explainer instead of TreeExplainer
explainer = shap.Explainer(models['XGB'])
shap_values = explainer(X_test)

# Visualizations
shap.summary_plot(shap_values, X_test)



# %% [markdown]
# * **Red** = higher feature values
# 
# * **Blue** = lower feature values
# 
# * **Right** = pushes toward AI-generated label (1)
# 
# * **Left** = pushes toward human-written label (0)

# %% [code]
# SHAP Summary Plot (Beeswarm)
# Using the Explanation object works better with newer SHAP versions
shap.summary_plot(shap_explanation, X_train, show=False)
plt.gcf().savefig('shap_summary_plot.png', dpi=300, bbox_inches='tight')
plt.show()

# %% [code]
# SHAP Global Feature Importance (Bar Plot)
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_explanation, X_train, plot_type='bar', show=False)
plt.tight_layout()
plt.savefig('shap_global_importance.png', dpi=300)
plt.show()

