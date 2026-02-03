from setuptools import setup, find_packages
import os

# Read the contents of README file
with open('README.md', 'r', encoding='utf-8') as f:
    long_description = f.read()

# Read version from package
with open(os.path.join('nlp_preprocessor', '__version__.py'), 'r') as f:
    exec(f.read())

setup(
    name='nlp-preprocessor',
    version=__version__,
    author='sd983',
    author_email='sd983@example.com',
    description='A comprehensive NLP text preprocessing library',
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/sd983/nlp-preprocessor',
    packages=find_packages(),
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Developers',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.7',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Topic :: Scientific/Engineering',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Text Processing',
        'Topic :: Text Processing :: Linguistic',
    ],
    python_requires='>=3.7',
    install_requires=[
        'nltk>=3.6',
    ],
    extras_require={
        'spacy': ['spacy>=3.0'],
        'dev': [
            'pytest>=6.0',
            'pytest-cov>=2.12',
            'sphinx>=4.0',
            'sphinx-rtd-theme>=0.5',
            'twine>=3.0',
            'wheel>=0.36',
        ],
        'all': ['spacy>=3.0'],
    },
    keywords=['nlp', 'text preprocessing', 'tokenization', 'stemming', 'lemmatization'],
    project_urls={
        'Documentation': 'https://nlp-preprocessor.readthedocs.io/',
        'Source': 'https://github.com/sd983/nlp-preprocessor',
        'Tracker': 'https://github.com/sd983/nlp-preprocessor/issues',
    },
)