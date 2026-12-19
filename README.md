## Install

    pip install -r requirements.txt
    python -c "import nltk; nltk.download('stopwords')"

## Run, in this order

    IF books not already downloaded :
    python download_epubs.py history 30        # repeat for each theme (si c'est pas encore fait)
    IF txt files not already extracted :
    python preparer_epubs.py                    # data/raw -> data/extracted
    
    python app.py                           
## Files

| File | Role |
|---|---|
| download_epubs.py | download epubs + metadata.csv (title, author, words) |
| preparer_epubs.py | epub -> txt |
