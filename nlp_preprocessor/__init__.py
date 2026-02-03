"""
NLP Text Preprocessing Library
A comprehensive library for text preprocessing tasks including
tokenization, stopword removal, stemming, and lemmatization.
"""

from .preprocessor import (
    TextPreprocessor,
    to_lowercase,
    tokenize_text,
    remove_stopwords,
    stem_text,
    lemmatize_text,
    clean_text,
    preprocess_pipeline
)

from .__version__ import __version__

__all__ = [
    'TextPreprocessor',
    'to_lowercase',
    'tokenize_text',
    'remove_stopwords',
    'stem_text',
    'lemmatize_text',
    'clean_text',
    'preprocess_pipeline',
    '__version__'
]

__version__ = __version__