API Reference
=============

This page provides detailed documentation for all classes and functions in the NLP Preprocessor library.

TextPreprocessor Class
----------------------

.. autoclass:: nlp_preprocessor.TextPreprocessor
   :members:
   :special-members: __init__
   :exclude-members: __weakref__

Functional API
--------------

These functions provide a simpler, functional interface to the preprocessing operations.

to_lowercase
^^^^^^^^^^^^

.. autofunction:: nlp_preprocessor.to_lowercase

tokenize_text
^^^^^^^^^^^^^

.. autofunction:: nlp_preprocessor.tokenize_text

remove_stopwords
^^^^^^^^^^^^^^^^

.. autofunction:: nlp_preprocessor.remove_stopwords

stem_text
^^^^^^^^^

.. autofunction:: nlp_preprocessor.stem_text

lemmatize_text
^^^^^^^^^^^^^^

.. autofunction:: nlp_preprocessor.lemmatize_text

clean_text
^^^^^^^^^^

.. autofunction:: nlp_preprocessor.clean_text

preprocess_pipeline
^^^^^^^^^^^^^^^^^^^

.. autofunction:: nlp_preprocessor.preprocess_pipeline

Module Constants
----------------

__version__
^^^^^^^^^^^

.. automodule:: nlp_preprocessor
   :members: __version__
   :undoc-members:

Exceptions
----------

The library may raise the following exceptions:

ImportError
^^^^^^^^^^^
Raised when required dependencies (NLTK or spaCy) are not installed.

ValueError
^^^^^^^^^^
Raised when invalid arguments are provided to functions.

RuntimeError
^^^^^^^^^^^^
Raised when attempting to use features not supported by the current backend.