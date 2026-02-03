"""
Main preprocessing module for NLP tasks.
"""

import re
import string
from typing import List, Optional, Union, Callable
import warnings
import os

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    from nltk.stem import PorterStemmer, WordNetLemmatizer
    from nltk.corpus import wordnet
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False


# Removed the NLTK_AVAILABLE block, as it is now handled by conftest.py


class TextPreprocessor:
    """
    A comprehensive text preprocessing class supporting multiple NLP tasks.
    
    This class provides methods for common text preprocessing tasks including
    lowercasing, tokenization, stopword removal, stemming, and lemmatization.
    It supports both NLTK and spaCy backends.
    """
    
    def __init__(self, 
                 backend: str = 'nltk',
                 language: str = 'english'):
        """
        Initialize the TextPreprocessor.
        
        Args:
            backend (str): Backend to use ('nltk' or 'spacy'). Defaults to 'nltk'.
            language (str): Language for processing. Defaults to 'english'.
            
        Raises:
            ImportError: If required backend is not installed.
            ValueError: If backend is not 'nltk' or 'spacy'.
        """
        self.backend = backend.lower()
        self.language = language
        
        if self.backend == 'nltk':
            if not NLTK_AVAILABLE:
                raise ImportError(
                    "NLTK is not installed. Install with: pip install nltk"
                )
            self.stop_words = set(stopwords.words(language))
            self.stemmer = PorterStemmer()
            self.lemmatizer = WordNetLemmatizer()
            self._spacy_nlp = None
            
        elif self.backend == 'spacy':
            if not SPACY_AVAILABLE:
                raise ImportError(
                    "spaCy is not installed. Install with: pip install spacy"
                )
            try:
                model_name = 'en_core_web_sm' if language == 'english' else language
                self._spacy_nlp = spacy.load(model_name)
            except OSError:
                raise ImportError(
                    f"spaCy model for '{language}' not found. "
                    f"Download with: python -m spacy download {model_name}"
                )
            self.stop_words = self._spacy_nlp.Defaults.stop_words
            self.stemmer = None
            self.lemmatizer = None
        else:
            raise ValueError(f"Backend must be 'nltk' or 'spacy', got '{backend}'")
    
    
    def to_lowercase(self, text: str) -> str:
        """
        Convert text to lowercase.
        
        Args:
            text (str): Input text.
            
        Returns:
            str: Lowercased text.
        """
        return text.lower()
    
    def tokenize(self, 
                 text: str, 
                 method: str = 'word',
                 keep_punctuation: bool = False) -> List[str]:
        """
        Tokenize text into words or sentences.
        
        Args:
            text (str): Input text.
            method (str): Tokenization method ('word' or 'sentence').
            keep_punctuation (bool): Whether to keep punctuation tokens.
            
        Returns:
            List[str]: List of tokens.
            
        Raises:
            ValueError: If method is not 'word' or 'sentence'.
        """
        if method == 'word':
            if self.backend == 'nltk':
                tokens = word_tokenize(text)
            else:  # spaCy
                doc = self._spacy_nlp(text)
                tokens = [token.text for token in doc]
        elif method == 'sentence':
            if self.backend == 'nltk':
                tokens = nltk.sent_tokenize(text)
            else:  # spaCy
                doc = self._spacy_nlp(text)
                tokens = [sent.text for sent in doc.sents]
        else:
            raise ValueError(f"Method must be 'word' or 'sentence', got '{method}'")
        
        if not keep_punctuation:
            tokens = [token for token in tokens 
                     if token not in string.punctuation]
        
        return tokens
    
    def remove_stopwords(self, 
                        tokens: Union[str, List[str]], 
                        custom_stopwords: Optional[List[str]] = None) -> List[str]:
        """
        Remove stopwords from text or tokens.
        
        Args:
            tokens: Input text as string or list of tokens.
            custom_stopwords: Additional stopwords to remove.
            
        Returns:
            List[str]: Tokens without stopwords.
        """
        if isinstance(tokens, str):
            tokens = self.tokenize(tokens)
        
        stopwords_set = set(self.stop_words)
        if custom_stopwords:
            stopwords_set.update(custom_stopwords)
        
        return [token for token in tokens if token.lower() not in stopwords_set]
    
    def stem(self, tokens: Union[str, List[str]]) -> List[str]:
        """
        Apply stemming to tokens.
        
        Note: Only available with NLTK backend.
        
        Args:
            tokens: Input text as string or list of tokens.
            
        Returns:
            List[str]: Stemmed tokens.
            
        Raises:
            RuntimeError: If using spaCy backend.
        """
        if self.backend == 'spacy':
            raise RuntimeError("Stemming is only available with NLTK backend")
        
        if isinstance(tokens, str):
            tokens = self.tokenize(tokens)
        
        return [self.stemmer.stem(token) for token in tokens]
    
    def lemmatize(self, 
                 tokens: Union[str, List[str]], 
                 pos_tag: bool = False) -> List[str]:
        """
        Apply lemmatization to tokens.
        
        Args:
            tokens: Input text as string or list of tokens.
            pos_tag: Whether to use POS tagging for better lemmatization.
            
        Returns:
            List[str]: Lemmatized tokens.
        """
        if isinstance(tokens, str):
            tokens = self.tokenize(tokens)
        
        if self.backend == 'nltk':
            if pos_tag:
                pos_tags = nltk.pos_tag(tokens)
                lemmas = []
                for token, tag in pos_tags:
                    pos = self._get_wordnet_pos(tag)
                    lemma = self.lemmatizer.lemmatize(token, pos=pos) if pos else self.lemmatizer.lemmatize(token)
                    lemmas.append(lemma)
                return lemmas
            else:
                return [self.lemmatizer.lemmatize(token) for token in tokens]
        else:  # spaCy
            text = ' '.join(tokens)
            doc = self._spacy_nlp(text)
            return [token.lemma_ for token in doc]
    
    def _get_wordnet_pos(self, treebank_tag: str) -> str:
        """Convert treebank POS tag to WordNet POS tag."""
        if treebank_tag.startswith('J'):
            return wordnet.ADJ
        elif treebank_tag.startswith('V'):
            return wordnet.VERB
        elif treebank_tag.startswith('N'):
            return wordnet.NOUN
        elif treebank_tag.startswith('R'):
            return wordnet.ADV
        else:
            return wordnet.NOUN
    
    def clean_text(self, 
                  text: str,
                  remove_numbers: bool = True,
                  remove_special_chars: bool = True,
                  remove_extra_spaces: bool = True) -> str:
        """
        Clean text by removing unwanted characters.
        
        Args:
            text: Input text.
            remove_numbers: Whether to remove numbers.
            remove_special_chars: Whether to remove special characters.
            remove_extra_spaces: Whether to remove extra whitespace.
            
        Returns:
            str: Cleaned text.
        """
        cleaned = text
        
        if remove_numbers:
            cleaned = re.sub(r'\d+', '', cleaned)
        
        if remove_special_chars:
            # Keep letters, numbers (if not removed), spaces, and basic punctuation
            if remove_numbers:
                cleaned = re.sub(r'[^a-zA-Z\s.,!?]', '', cleaned)
            else:
                cleaned = re.sub(r'[^a-zA-Z0-9\s.,!?]', '', cleaned)
        
        if remove_extra_spaces:
            cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        
        return cleaned
    
    def preprocess_pipeline(self,
                           text: str,
                           steps: List[str] = None,
                           **kwargs) -> Union[str, List[str]]:
        """
        Apply a pipeline of preprocessing steps.
        
        Args:
            text: Input text.
            steps: List of steps to apply. Defaults to all steps.
                   Available steps: 'clean', 'lowercase', 'tokenize', 
                   'remove_stopwords', 'stem', 'lemmatize'.
            **kwargs: Additional arguments for specific steps.
            
        Returns:
            Processed text or tokens.
        """
        if steps is None:
            steps = ['clean', 'lowercase', 'tokenize', 'remove_stopwords']
        
        current = text
        
        for step in steps:
            if step == 'clean':
                current = self.clean_text(current, **kwargs.get('clean_kwargs', {}))
            elif step == 'lowercase':
                current = self.to_lowercase(current)
            elif step == 'tokenize':
                current = self.tokenize(current, **kwargs.get('tokenize_kwargs', {}))
            elif step == 'remove_stopwords':
                current = self.remove_stopwords(current, **kwargs.get('stopwords_kwargs', {}))
            elif step == 'stem':
                current = self.stem(current)
            elif step == 'lemmatize':
                current = self.lemmatize(current, **kwargs.get('lemmatize_kwargs', {}))
            else:
                warnings.warn(f"Unknown step '{step}', skipping")
        
        return current


# Functional API
def _get_wordnet_pos(treebank_tag: str) -> str:
    """Convert treebank POS tag to WordNet POS tag."""
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    elif treebank_tag.startswith('N'):
        return wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN

def to_lowercase(text: str) -> str:
    """Convert text to lowercase."""
    return text.lower()


def tokenize_text(text: str, method: str = 'word', keep_punctuation: bool = False) -> List[str]:
    """Tokenize text using NLTK."""
    if not NLTK_AVAILABLE:
        raise ImportError("NLTK is required for this function")
    
    if method == 'word':
        tokens = word_tokenize(text)
    elif method == 'sentence':
        tokens = nltk.sent_tokenize(text)
    else:
        raise ValueError(f"Method must be 'word' or 'sentence', got '{method}'")
    
    if not keep_punctuation:
        tokens = [token for token in tokens 
                 if token not in string.punctuation]
        
    return tokens


def remove_stopwords(tokens: Union[str, List[str]], 
                    language: str = 'english',
                    custom_stopwords: Optional[List[str]] = None) -> List[str]:
    """Remove stopwords from tokens."""
    if not NLTK_AVAILABLE:
        raise ImportError("NLTK is required for this function")
    
    if isinstance(tokens, str):
        tokens = tokenize_text(tokens)
    
    stop_words = set(stopwords.words(language))
    if custom_stopwords:
        stop_words.update(custom_stopwords)
    
    return [token for token in tokens if token.lower() not in stop_words]


def stem_text(tokens: Union[str, List[str]]) -> List[str]:
    """Apply stemming to tokens."""
    if not NLTK_AVAILABLE:
        raise ImportError("NLTK is required for this function")
    
    if isinstance(tokens, str):
        tokens = tokenize_text(tokens)
    
    stemmer = PorterStemmer()
    return [stemmer.stem(token) for token in tokens]


def lemmatize_text(tokens: Union[str, List[str]], 
                  pos_tag: bool = False) -> List[str]:
    """Apply lemmatization to tokens."""
    if not NLTK_AVAILABLE:
        raise ImportError("NLTK is required for this function")
    
    if isinstance(tokens, str):
        tokens = tokenize_text(tokens)
    
    lemmatizer = WordNetLemmatizer()
    
    if pos_tag:
        pos_tags = nltk.pos_tag(tokens)
        lemmas = []
        for token, tag in pos_tags:
            pos = _get_wordnet_pos(tag)
            lemma = lemmatizer.lemmatize(token, pos=pos) if pos else lemmatizer.lemmatize(token)
            lemmas.append(lemma)
        return lemmas
    else:
        return [lemmatizer.lemmatize(token) for token in tokens]


def clean_text(text: str,
               remove_numbers: bool = True,
               remove_special_chars: bool = True,
               remove_extra_spaces: bool = True) -> str:
    """Clean text by removing unwanted characters."""
    cleaned = text
    
    if remove_numbers:
        cleaned = re.sub(r'\d+', '', cleaned)
    
    if remove_special_chars:
        if remove_numbers:
            cleaned = re.sub(r'[^a-zA-Z\s.,!?]', '', cleaned)
        else:
            cleaned = re.sub(r'[^a-zA-Z0-9\s.,!?]', '', cleaned)
    
    if remove_extra_spaces:
            cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    
    return cleaned


def preprocess_pipeline(text: str,
                       steps: List[Union[Callable, str]] = None,
                       **kwargs) -> Union[str, List[str]]:
    """
    Apply a custom pipeline of preprocessing functions.
    
    Args:
        text (str): Input text.
        steps (List[Union[Callable, str]]): List of functions or string names of functions to apply.

                                            If None, a default pipeline is used.

        **kwargs: Keyword arguments to pass to the respective functions.

                  Example: clean_kwargs={'remove_numbers': True},

                           tokenize_kwargs={'method': 'word'}

    
    Returns:

        Processed text or tokens.

    """
    if steps is None:
        steps = [clean_text, to_lowercase, tokenize_text, remove_stopwords]
    
    current = text
    
    for step in steps:
        if isinstance(step, str):
            if step == 'clean_text':
                current = clean_text(current, **kwargs.get('clean_kwargs', {}))
            elif step == 'to_lowercase':
                current = to_lowercase(current)
            elif step == 'tokenize_text':
                current = tokenize_text(current, **kwargs.get('tokenize_kwargs', {}))
            elif step == 'remove_stopwords':
                current = remove_stopwords(current, **kwargs.get('stopwords_kwargs', {}))
            elif step == 'stem_text':
                current = stem_text(current)
            elif step == 'lemmatize_text':
                current = lemmatize_text(current, **kwargs.get('lemmatize_kwargs', {}))
            else:
                warnings.warn(f"Unknown step '{step}', skipping")
        else: # Assume it's a callable function
            # For custom functions in the pipeline, we expect them to handle their own kwargs
            # Or be called with specific kwargs by the user in the lambda
            current = step(current)
            
    return current
