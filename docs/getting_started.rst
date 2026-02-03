Getting Started
===============

Installation
------------

Basic Installation
^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   pip install nlp-preprocessor

With spaCy Support
^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   pip install nlp-preprocessor[spacy]

Development Installation
^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   git clone https://github.com/yourusername/nlp-preprocessor.git
   cd nlp-preprocessor
   pip install -e ".[dev]"

Basic Usage
-----------

Using the Class Interface
^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   from nlp_preprocessor import TextPreprocessor

   # Initialize with NLTK backend
   preprocessor = TextPreprocessor(backend='nltk')

   # Or with spaCy backend
   preprocessor = TextPreprocessor(backend='spacy')

   # Process text
   text = "Hello World! This is an example."
   
   # Individual operations
   cleaned = preprocessor.clean_text(text)
   tokens = preprocessor.tokenize(text)
   filtered = preprocessor.remove_stopwords(tokens)
   stemmed = preprocessor.stem(filtered)

   # Using pipeline
   processed = preprocessor.preprocess_pipeline(
       text,
       steps=['clean', 'lowercase', 'tokenize', 'remove_stopwords', 'stem']
   )

Using the Functional API
^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   from nlp_preprocessor import (
       clean_text,
       to_lowercase,
       tokenize_text,
       remove_stopwords,
       stem_text
   )

   text = "Hello World! This is an example."

   # Chain operations
   cleaned = clean_text(text)
   lowered = to_lowercase(cleaned)
   tokens = tokenize_text(lowered)
   filtered = remove_stopwords(tokens)
   stemmed = stem_text(filtered)

Configuration
-------------

Language Support
^^^^^^^^^^^^^^^^

The library supports multiple languages:

.. code-block:: python

   # English (default)
   preprocessor = TextPreprocessor(language='english')

   # Other languages (NLTK backend only)
   preprocessor = TextPreprocessor(language='french')
   preprocessor = TextPreprocessor(language='spanish')

Custom Stopwords
^^^^^^^^^^^^^^^^

You can add custom stopwords:

.. code-block:: python

   preprocessor = TextPreprocessor()
   custom_stopwords = ['custom', 'words', 'to', 'remove']
   filtered = preprocessor.remove_stopwords(
       tokens,
       custom_stopwords=custom_stopwords
   )

Text Cleaning Options
^^^^^^^^^^^^^^^^^^^^^

Customize text cleaning:

.. code-block:: python

   cleaned = preprocessor.clean_text(
       text,
       remove_numbers=False,        # Keep numbers
       remove_special_chars=True,   # Remove special characters
       remove_extra_spaces=True     # Remove extra spaces
   )

Common Patterns
---------------

Complete Preprocessing Pipeline
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   from nlp_preprocessor import TextPreprocessor

   def preprocess_text(text):
       preprocessor = TextPreprocessor()
       
       return preprocessor.preprocess_pipeline(
           text,
           steps=[
               'clean',           # Remove unwanted characters
               'lowercase',       # Convert to lowercase
               'tokenize',        # Split into words
               'remove_stopwords', # Remove common words
               'lemmatize'        # Lemmatize words
           ]
       )

Batch Processing
^^^^^^^^^^^^^^^^

.. code-block:: python

   from nlp_preprocessor import TextPreprocessor

   preprocessor = TextPreprocessor()
   
   documents = [
       "First document text.",
       "Second document with more text.",
       "Third document here."
   ]
   
   processed_docs = [
       preprocessor.preprocess_pipeline(doc)
       for doc in documents
   ]

Next Steps
----------

* Learn about the :doc:`API Reference <api>`
* Check out :doc:`Examples <examples>`
* Explore advanced features and customization options