"""
Unit tests for the NLP Preprocessor library.
"""

import pytest
import sys
import os
import nltk

# Add parent directory to path to import the package
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from nlp_preprocessor import (
    TextPreprocessor,
    to_lowercase,
    tokenize_text,
    remove_stopwords,
    stem_text,
    lemmatize_text,
    clean_text,
    preprocess_pipeline
)

class TestTextPreprocessor:
    """Test cases for TextPreprocessor class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.text = "The quick brown foxes are jumping over the lazy dogs!"
        self.preprocessor = TextPreprocessor(backend='nltk')
    
    def test_to_lowercase(self):
        """Test lowercase conversion."""
        result = self.preprocessor.to_lowercase(self.text)
        expected = "the quick brown foxes are jumping over the lazy dogs!"
        assert result == expected
    
    def test_tokenize_word(self):
        """Test word tokenization."""
        tokens = self.preprocessor.tokenize(self.text, method='word')
        assert isinstance(tokens, list)
        assert len(tokens) > 0
        assert 'quick' in tokens
        assert 'foxes' in tokens
    
    def test_tokenize_sentence(self):
        """Test sentence tokenization."""
        multi_sentence = "First sentence. Second sentence!"
        tokens = self.preprocessor.tokenize(multi_sentence, method='sentence')
        assert len(tokens) == 2
        assert tokens[0] == "First sentence."
        assert tokens[1] == "Second sentence!"
    
    def test_remove_stopwords(self):
        """Test stopword removal."""
        tokens = self.preprocessor.tokenize(self.text)
        filtered = self.preprocessor.remove_stopwords(tokens)
        
        # Check that stopwords are removed
        stopwords = {'the', 'are', 'over'}
        for stopword in stopwords:
            assert stopword not in filtered
        
        # Check that non-stopwords remain
        assert 'quick' in filtered
        assert 'foxes' in filtered
    
    def test_remove_stopwords_with_custom(self):
        """Test stopword removal with custom stopwords."""
        tokens = self.preprocessor.tokenize(self.text)
        custom_stopwords = ['quick', 'lazy']
        filtered = self.preprocessor.remove_stopwords(tokens, custom_stopwords=custom_stopwords)
        
        assert 'quick' not in filtered
        assert 'lazy' not in filtered
        assert 'foxes' in filtered
    
    def test_stem(self):
        """Test stemming."""
        tokens = ['jumping', 'foxes', 'dogs']
        stemmed = self.preprocessor.stem(tokens)
        
        assert isinstance(stemmed, list)
        assert len(stemmed) == len(tokens)
        assert 'jump' in stemmed or 'jump' in stemmed[0].lower()
    
    def test_lemmatize(self):
        """Test lemmatization."""
        tokens = ['jumping', 'foxes', 'dogs', 'better']
        lemmatized = self.preprocessor.lemmatize(tokens, pos_tag=True)
        
        assert isinstance(lemmatized, list)
        assert len(lemmatized) == len(tokens)
        assert 'jump' in lemmatized
    
    def test_clean_text(self):
        """Test text cleaning."""
        dirty_text = "Hello123 World!   @#Special chars"
        cleaned = self.preprocessor.clean_text(
            dirty_text,
            remove_numbers=True,
            remove_special_chars=True,
            remove_extra_spaces=True
        )
        
        assert '123' not in cleaned
        assert '@#' not in cleaned
        assert cleaned == "Hello World! Special chars"
    
    def test_preprocess_pipeline(self):
        """Test preprocessing pipeline."""
        result = self.preprocessor.preprocess_pipeline(
            self.text,
            steps=['clean', 'lowercase', 'tokenize', 'remove_stopwords']
        )
        
        assert isinstance(result, list)
        assert len(result) > 0
        assert 'the' not in result  # Stopword removed
        assert all(word.islower() for word in result)  # All lowercase
    
    def test_preprocess_pipeline_custom_steps(self):
        """Test preprocessing pipeline with custom steps."""
        result = self.preprocessor.preprocess_pipeline(
            self.text,
            steps=['lowercase', 'tokenize']
        )
        
        assert isinstance(result, list)
        assert 'the' in result  # Stopwords not removed
    
    def test_invalid_backend(self):
        """Test initialization with invalid backend."""
        with pytest.raises(ValueError):
            TextPreprocessor(backend='invalid')
    
    @pytest.mark.skipif(
        'spacy' not in sys.modules,
        reason="spaCy not installed"
    )
    def test_spacy_backend(self):
        """Test spaCy backend."""
        try:
            preprocessor = TextPreprocessor(backend='spacy')
            tokens = preprocessor.tokenize(self.text)
            assert isinstance(tokens, list)
            assert len(tokens) > 0
        except ImportError:
            pytest.skip("spaCy model not available")


class TestFunctionalAPI:
    """Test cases for functional API."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.text = "The quick brown foxes are jumping over the lazy dogs!"
    
    def test_to_lowercase_function(self):
        """Test to_lowercase function."""
        result = to_lowercase(self.text)
        expected = "the quick brown foxes are jumping over the lazy dogs!"
        assert result == expected
    
    def test_tokenize_text_function(self):
        """Test tokenize_text function."""
        tokens = tokenize_text(self.text)
        assert isinstance(tokens, list)
        assert len(tokens) > 0
        assert 'quick' in tokens
    
    def test_remove_stopwords_function(self):
        """Test remove_stopwords function."""
        tokens = tokenize_text(self.text)
        filtered = remove_stopwords(tokens)
        assert 'the' not in filtered
        assert 'are' not in filtered
        assert 'quick' in filtered
    
    def test_stem_text_function(self):
        """Test stem_text function."""
        tokens = ['jumping', 'foxes', 'dogs']
        stemmed = stem_text(tokens)
        assert isinstance(stemmed, list)
        assert len(stemmed) == len(tokens)
    
    def test_lemmatize_text_function(self):
        """Test lemmatize_text function."""
        tokens = ['jumping', 'foxes', 'dogs']
        lemmatized = lemmatize_text(tokens)
        assert isinstance(lemmatized, list)
        assert len(lemmatized) == len(tokens)
    
    def test_clean_text_function(self):
        """Test clean_text function."""
        dirty_text = "Test123 with @#$ special chars   "
        cleaned = clean_text(
            dirty_text,
            remove_numbers=True,
            remove_special_chars=True,
            remove_extra_spaces=True
        )
        assert '123' not in cleaned
        assert '@#$' not in cleaned
        assert cleaned == "Test with special chars"
    
    def test_preprocess_pipeline_function(self):
        """Test preprocess_pipeline function."""
        pipeline = [
            lambda x: clean_text(x, remove_numbers=True),
            to_lowercase,
            tokenize_text,
            lambda x: remove_stopwords(x, custom_stopwords=['quick', 'lazy'])
        ]
        
        result = preprocess_pipeline(self.text, steps=pipeline)
        
        assert isinstance(result, list)
        assert 'quick' not in result
        assert 'lazy' not in result
        assert 'foxes' in result
    
    def test_import_error_handling(self):
        """Test import error handling in functional API."""
        # Mock NLTK not being available
        import nlp_preprocessor.preprocessor as preprocessor_module
        original_nltk_available = preprocessor_module.NLTK_AVAILABLE
        preprocessor_module.NLTK_AVAILABLE = False
        
        try:
            with pytest.raises(ImportError):
                tokenize_text(self.text)
        finally:
            preprocessor_module.NLTK_AVAILABLE = original_nltk_available


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_empty_string(self):
        """Test processing empty string."""
        preprocessor = TextPreprocessor()
        
        # Test all methods with empty string
        assert preprocessor.to_lowercase("") == ""
        assert preprocessor.tokenize("") == []
        assert preprocessor.remove_stopwords("") == []
        assert preprocessor.clean_text("") == ""
        
        # Test pipeline with empty string
        result = preprocessor.preprocess_pipeline("")
        assert result == []
    
    def test_whitespace_only(self):
        """Test processing whitespace-only string."""
        preprocessor = TextPreprocessor()
        text = "   \n\t  "
        
        cleaned = preprocessor.clean_text(text, remove_extra_spaces=True)
        assert cleaned == ""
        
        tokens = preprocessor.tokenize(text)
        assert tokens == []
    
    def test_special_characters_only(self):
        """Test processing string with only special characters."""
        preprocessor = TextPreprocessor()
        text = "@#$%^&*()"
        
        cleaned = preprocessor.clean_text(
            text,
            remove_special_chars=True,
            remove_extra_spaces=True
        )
        assert cleaned == ""
    
    def test_mixed_languages(self):
        """Test processing text with mixed languages."""
        preprocessor = TextPreprocessor(language='english')
        text = "Hello world! Bonjour le monde! Hola mundo!"
        
        tokens = preprocessor.tokenize(text)
        assert isinstance(tokens, list)
        assert len(tokens) > 0
    
    def test_numbers_in_text(self):
        """Test processing text with numbers."""
        preprocessor = TextPreprocessor()
        text = "I have 3 apples and 5 oranges"
        
        # Test with numbers removed
        cleaned_without = preprocessor.clean_text(text, remove_numbers=True)
        assert '3' not in cleaned_without
        assert '5' not in cleaned_without
        
        # Test with numbers kept
        cleaned_with = preprocessor.clean_text(text, remove_numbers=False)
        assert '3' in cleaned_with
        assert '5' in cleaned_with


def test_version():
    """Test version import."""
    from nlp_preprocessor import __version__
    assert isinstance(__version__, str)
    assert len(__version__) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
