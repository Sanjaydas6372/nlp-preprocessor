## Quick Start

### Basic Usage

```python
from nlp_preprocessor import TextPreprocessor

# Initialize the preprocessor
preprocessor = TextPreprocessor(backend='nltk', language='english')

# Process some text
text = "The quick brown foxes are jumping over the lazy dogs!"

# Use individual methods
lowercase_text = preprocessor.to_lowercase(text)
tokens = preprocessor.tokenize(text)
clean_tokens = preprocessor.remove_stopwords(tokens)
stemmed = preprocessor.stem(clean_tokens)
lemmatized = preprocessor.lemmatize(clean_tokens)

# Or use the complete pipeline
processed = preprocessor.preprocess_pipeline(
    text,
    steps=['clean', 'lowercase', 'tokenize', 'remove_stopwords', 'lemmatize']
)

print(f"Original: {text}")
print(f"Processed: {processed}")