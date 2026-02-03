# NLP Text Preprocessor 📚🔠

[![Python Version](https://img.shields.io/badge/python-3.7%2B-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![GitHub Release](https://img.shields.io/github/v/release/Sanjaydas6372/nlp-preprocessor)](https://github.com/Sanjaydas6372/nlp-preprocessor/releases)
[![GitHub Issues](https://img.shields.io/github/issues/Sanjaydas6372/nlp-preprocessor)](https://github.com/Sanjaydas6372/nlp-preprocessor/issues)
[![GitHub Stars](https://img.shields.io/github/stars/Sanjaydas6372/nlp-preprocessor)](https://github.com/Sanjaydas6372/nlp-preprocessor/stargazers)
[![GitHub Forks](https://img.shields.io/github/forks/Sanjaydas6372/nlp-preprocessor)](https://github.com/Sanjaydas6372/nlp-preprocessor/network)

A comprehensive Python library for text preprocessing tasks in Natural Language Processing (NLP). This library provides both object-oriented and functional interfaces for common text preprocessing operations with support for multiple backends (NLTK and spaCy).

## 🌟 Features

- **Text Cleaning**: Remove numbers, special characters, and extra spaces
- **Case Conversion**: Convert text to lowercase
- **Tokenization**: Word and sentence tokenization
- **Stopword Removal**: Remove common stopwords with support for custom lists
- **Stemming**: Reduce words to their root form using Porter Stemmer
- **Lemmatization**: Reduce words to their dictionary form using WordNet
- **Pipeline Support**: Chain multiple preprocessing steps
- **Multiple Backends**: Support for both NLTK and spaCy
- **Customizable**: Flexible configuration for different use cases
- **Well Tested**: Comprehensive test suite with high coverage
- **Production Ready**: Proper error handling and documentation

📁 Project Structure

nlp_text_preprocessor/
├── nlp_preprocessor/           # Main package
│   ├── __init__.py            # Package exports
│   ├── __version__.py         # Version info
│   └── preprocessor.py        # Core preprocessing logic
├── tests/                     # Unit tests
│   ├── __init__.py
│   └── test_preprocessor.py
├── docs/                      # Documentation
│   ├── conf.py
│   ├── index.rst
│   ├── getting_started.rst
│   ├── api.rst
│   └── examples.rst
├── examples/                  # Usage examples
│   └── example_usage.py
├── .gitignore                # Git ignore rules
├── .coveragerc              # Test coverage config
├── LICENSE                  # MIT License
├── MANIFEST.in             # Package distribution files
├── README.md               # This file
├── requirements.txt        # Dependencies
├── setup.cfg              # Package configuration
└── setup.py               # Installation script

✨ Features
✅ Text Cleaning: Remove numbers, special characters, extra spaces

✅ Case Conversion: Convert text to lowercase

✅ Tokenization: Word and sentence tokenization

✅ Stopword Removal: Remove common stopwords

✅ Stemming: Reduce words to root form (Porter Stemmer)

✅ Lemmatization: Reduce words to dictionary form (WordNet)

✅ Pipeline Processing: Chain multiple preprocessing steps

✅ Multiple Backends: Support for NLTK and spaCy

✅ Customizable: Flexible configuration options

📦 Installation
Basic Installation
pip install nlp-preprocessor

With spaCy Support
pip install nlp-preprocessor[spacy]
python -m spacy download en_core_web_sm

Development Installation
git clone https://github.com/Sanjaydas6372/nlp-preprocessor.git
cd nlp-preprocessor
pip install -e ".[dev]"

NLTK Data Setup
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger')"

📞 Support
Issues: https://github.com/Sanjaydas6372/nlp-preprocessor/issues

Repository: https://github.com/Sanjaydas6372/nlp-preprocessor

🏆 Acknowledgments
NLTK - Natural Language Toolkit

spaCy - Industrial-strength NLP

All contributors and users
