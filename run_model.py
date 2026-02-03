import os
import nltk
from nlp_preprocessor import TextPreprocessor, preprocess_pipeline

def setup_nltk_data_for_script():
    """
    Sets up NLTK data path and downloads necessary resources for standalone script execution.
    """
    # Set a temporary directory for NLTK data relative to the script
    nltk_data_path = os.path.join(os.path.dirname(__file__), 'nltk_data')
    os.makedirs(nltk_data_path, exist_ok=True)
    
    # Set NLTK_DATA environment variable for the current process
    os.environ["NLTK_DATA"] = nltk_data_path
    nltk.data.path.insert(0, nltk_data_path) # Prepend to ensure it's checked first

    print(f"[Script NLTK Setup] NLTK_DATA environment variable set to: {os.environ.get('NLTK_DATA')}")
    print(f"[Script NLTK Setup] NLTK data paths: {nltk.data.path}")

    # Explicitly include 'averaged_perceptron_tagger_eng' as it is a common missing resource for pos_tag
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
            print(f"[Script NLTK Setup] Downloading NLTK resource: {resource}")
            nltk.download(resource, download_dir=nltk_data_path, quiet=True)
    
    print(f"[Script NLTK Setup] Contents of NLTK data directory ({nltk_data_path}): {os.listdir(nltk_data_path)}")

def run_demonstration():
    """
    Demonstrates the functionality of the TextPreprocessor class and the functional API.
    """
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

if __name__ == "__main__":
    run_demonstration()