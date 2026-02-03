NLP Preprocessor Documentation
==============================

Welcome to the NLP Preprocessor documentation!

This library provides comprehensive text preprocessing functionality for Natural Language Processing (NLP) tasks.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   getting_started
   api
   examples

Features
--------

* **Text Cleaning**: Remove unwanted characters, numbers, and extra spaces
* **Case Conversion**: Convert text to lowercase
* **Tokenization**: Split text into words or sentences
* **Stopword Removal**: Filter out common stopwords
* **Stemming**: Reduce words to their root form
* **Lemmatization**: Reduce words to their dictionary form
* **Pipeline Processing**: Chain multiple preprocessing steps
* **Multiple Backends**: Support for NLTK and spaCy

Quick Example
-------------

.. code-block:: python

   from nlp_preprocessor import TextPreprocessor

   # Initialize preprocessor
   preprocessor = TextPreprocessor()

   # Process text
   text = "The quick brown foxes are jumping!"
   processed = preprocessor.preprocess_pipeline(
       text,
       steps=['clean', 'lowercase', 'tokenize', 'remove_stopwords']
   )

   print(processed)
   # Output: ['quick', 'brown', 'foxes', 'jumping']

Installation
------------

.. code-block:: bash

   pip install nlp-preprocessor

   # With spaCy support
   pip install nlp-preprocessor[spacy]

   # Download necessary NLTK data (if using NLTK backend)
   python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger'); nltk.download('punkt_tab'); nltk.download('averaged_perceptron_tagger_eng')"

Indices and Tables
------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
