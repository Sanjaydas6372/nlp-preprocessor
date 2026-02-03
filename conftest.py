import pytest
import nltk
import os

@pytest.fixture(scope="session", autouse=True)
def setup_nltk_data():
    # Set a temporary directory for NLTK data
    nltk_data_path = os.path.join(os.path.dirname(__file__), 'tests', 'nltk_data')
    os.makedirs(nltk_data_path, exist_ok=True)
    
    # Set NLTK_DATA environment variable
    os.environ["NLTK_DATA"] = nltk_data_path
    nltk.data.path.insert(0, nltk_data_path) # Prepend to ensure it's checked first

    print(f"NLTK_DATA environment variable set to: {os.environ.get('NLTK_DATA')}")
    print(f"NLTK data paths: {nltk.data.path}")

    # Download required NLTK resources if not already present
    resources = ['punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng']
    for resource in resources:
        try:
            # Adjust the lookup based on common NLTK resource categories
            if resource == 'punkt':
                nltk.data.find(f'tokenizers/{resource}')
            elif resource == 'stopwords':
                nltk.data.find(f'corpora/{resource}')
            elif resource in ['wordnet', 'wordnet_ic', 'omw-1.4']:
                # WordNet and its related resources are often in 'corpora'
                nltk.data.find(f'corpora/{resource}')
            elif resource == 'averaged_perceptron_tagger':
                nltk.data.find(f'taggers/{resource}')
            elif resource == 'averaged_perceptron_tagger_eng':
                nltk.data.find(f'taggers/{resource}') # Explicitly look for the English tagger
            else:
                # Fallback for other resources, trying common locations
                nltk.data.find(f'tokenizers/{resource}')
        except LookupError:
            print(f"Downloading NLTK resource: {resource}")
            nltk.download(resource, download_dir=nltk_data_path, quiet=True)
    
    # Always print contents of NLTK data directory for debugging
    print(f"Contents of NLTK data directory ({nltk_data_path}): {os.listdir(nltk_data_path)}")
