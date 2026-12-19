## Install

This project needs Python 3.12 (gensim does not install on Python 3.13 or 3.14).

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python -c "import nltk; nltk.download('stopwords')"

If your default Python is not 3.12, use `uv` to get it:

    pip install uv
    uv venv --python 3.12
    source .venv/bin/activate
    uv pip install -r requirements.txt
    python -c "import nltk; nltk.download('stopwords')"

## Run

The extracted texts of all the books are already in the repository (`uploads/`), so you can run the app directly:

    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    python app.py

Then open http://127.0.0.1:5000 in your browser.


## Download the corpus (optional)

The extracted texts of all the books are already in the repository (`uploads/`), so you do not need this section to run the app.

If you want to download the corpus again from scratch, use these commands. Each one downloads 25 books for one theme:

    python download_epubs.py history 25
    python download_epubs.py psychology 25
    python download_epubs.py economics 25
    python download_epubs.py travel.literature 25
    python download_epubs.py science.fiction 25
    python download_epubs.py politics 25
    python download_epubs.py business 25
    python download_epubs.py science 25

Then extract the text from the EPUB files:

    python preparer_epubs.py        # data/raw -> data/extracted
