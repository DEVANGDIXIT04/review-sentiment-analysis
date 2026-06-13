"""
Text preprocessing utilities (pure Python / NumPy, no external NLP libs).

Steps: lowercase -> strip punctuation -> tokenize on whitespace ->
remove very short tokens and a small English stop-word list.
"""
import re

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "be",
    "been", "to", "of", "in", "on", "for", "with", "as", "at", "by", "it",
    "this", "that", "i", "my", "me", "we", "you", "he", "she", "they", "them",
    "so", "if", "then", "than", "too", "very", "can", "will", "just", "have",
    "has", "had", "do", "does", "did", "from", "after", "over", "out",
}

_token_re = re.compile(r"[a-z']+")


def tokenize(text: str):
    text = text.lower()
    tokens = _token_re.findall(text)
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def preprocess_corpus(texts):
    return [tokenize(t) for t in texts]
