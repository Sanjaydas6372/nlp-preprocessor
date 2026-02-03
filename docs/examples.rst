Examples
========

This section provides various examples demonstrating how to use the `nlp-preprocessor` library.

Basic Preprocessing Pipeline
----------------------------

This example showcases the basic usage of the `TextPreprocessor` class and the functional API to perform a series of common preprocessing steps.

.. code-block:: python

   import os
   import nltk
   from nlp_preprocessor import TextPreprocessor, preprocess_pipeline

   def setup_nltk_data_for_script():
       """
       Sets up NLTK data path and downloads necessary resources for standalone script execution.
       """
       nltk_data_path = os.path.join(os.path.dirname(__file__), 'nltk_data') # Adjusted path
       os.makedirs(nltk_data_path, exist_ok=True)
       os.environ["NLTK_DATA"] = nltk_data_path
       nltk.data.path.insert(0, nltk_data_path)

       resources = ['punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger', 'punkt_tab', 'averaged_perceptron_tagger_eng']
       for resource in resources:
           try:
               if resource == 'punkt':
                   nltk.data.find(f'tokenizers/{resource}')
               elif resource == 'stopwords':
                   nltk.data.find(f'corpora/{resource}')
               elif resource in ['wordnet', 'wordnet_ic', 'omw-1.4']:
                   nltk.data.find(f'corpora/{resource}')
               elif resource == 'averaged_perceptron_tagger':
                   nltk.data.find(f'taggers/{resource}')
               elif resource == 'punkt_tab':
                   nltk.data.find(f'tokenizers/{resource}')
               elif resource == 'averaged_perceptron_tagger_eng':
                   nltk.data.find(f'taggers/{resource}')
               else:
                   nltk.data.find(f'tokenizers/{resource}')
           except LookupError:
               nltk.download(resource, download_dir=nltk_data_path, quiet=True)

   if __name__ == "__main__":
       setup_nltk_data_for_script() # Ensure NLTK data is set up

       text = "The quick brown foxes are jumping over the lazy dogs! It is 2026. @#This is some extra messy text."
       
       print("Original Text:")
       print(text)
       print("\n" + "="*50 + "\n")

       # --- Demonstrate TextPreprocessor Class ---
       print("--- Using TextPreprocessor Class (NLTK Backend) ---")
       preprocessor_nltk = TextPreprocessor(backend='nltk')
       
       # Pipeline demonstration
       class_pipeline_result = preprocessor_nltk.preprocess_pipeline(
           text,
           steps=['clean', 'lowercase', 'tokenize', 'remove_stopwords', 'lemmatize'],
           clean_kwargs={'remove_numbers': True, 'remove_special_chars': True, 'remove_extra_spaces': True},
           tokenize_kwargs={'method': 'word', 'keep_punctuation': False},
           lemmatize_kwargs={'pos_tag': True}
       )
       print("Class Pipeline (Clean, Lowercase, Tokenize, Remove Stopwords, Lemmatize):")
       print(class_pipeline_result)
       print("\n" + "-"*50 + "\n")

       # --- Demonstrate Functional API ---
       print("--- Using Functional API ---")

       # Functional pipeline demonstration
       functional_pipeline_result = preprocess_pipeline(
           text,
           steps=['clean_text', 'to_lowercase', 'tokenize_text', 'remove_stopwords', 'lemmatize_text'],
           clean_kwargs={'remove_numbers': True, 'remove_special_chars': True, 'remove_extra_spaces': True},
           tokenize_kwargs={'method': 'word', 'keep_punctuation': False},
           stopwords_kwargs={'language': 'english'},
           lemmatize_kwargs={'pos_tag': True}
       )
       print("Functional Pipeline (Clean, Lowercase, Tokenize, Remove Stopwords, Lemmatize):")
       print(functional_pipeline_result)
       print("\n" + "="*50 + "\n")

