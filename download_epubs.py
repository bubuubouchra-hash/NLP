
import csv
import os
import re
import sys
import time
import zipfile

import requests
from bs4 import BeautifulSoup

BASE = "https://www.safahat.org"
HEADERS = {"User-Agent": "Mozilla/5.0 (projet NLP USTHB)"}
MIN_WORDS = 5000     # ignore books with fewer words
DELAY = 1.0          # seconds between 2 requests (don't overload the site)

# a book link looks like /books/123456/
book_pattern = re.compile(r"/books/(\d{6,})/?$")
# the word count on the page looks like: 12,345 كلمة (can be arabic digits)
words_pattern = re.compile(r"([٠-٩0-9][٠-٩0-9,٬]*)\s*كلمة")
arabic_digits = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


# ---------------------------------------------------------------
# 1. GET with 3 tries
# ---------------------------------------------------------------
def get(url, stream=False):
    for attempt in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=60, stream=stream)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 2:      # 3rd failure -> give up
                raise
            time.sleep(2 * (attempt + 1))


# ---------------------------------------------------------------
# 2. Get the ids of the books of one category page
# ---------------------------------------------------------------
def get_book_ids(slug, page):
    # page 1 = base url, next pages = .../<slug>/2/, .../<slug>/3/ ...
    url = BASE + "/books/categories/" + slug + "/"
    if page > 1:
        url = url + str(page) + "/"

    try:
        html = get(url).text
    except requests.HTTPError:
        return []                 # page doesn't exist -> end of category

    soup = BeautifulSoup(html, "html.parser")
    ids = []
    for a in soup.find_all("a", href=True):
        m = book_pattern.search(a["href"])
        if m and m.group(1) not in ids:
            ids.append(m.group(1))
    return ids


# ---------------------------------------------------------------
# 3. Get info of one book from its page
# ---------------------------------------------------------------
def book_info(book_id):
    html = get(BASE + "/books/" + book_id + "/").text
    soup = BeautifulSoup(html, "html.parser")

    # epub link: search for a link ending with .epub
    epub_url = None
    for a in soup.find_all("a", href=True):
        if a["href"].lower().endswith(".epub"):
            epub_url = a["href"]
            break
    if epub_url is None:          # default link if not found
        epub_url = "https://downloads.hindawi.org/books/" + book_id + ".epub"

    # number of words
    words = None
    m = words_pattern.search(soup.get_text(" "))
    if m:
        number = m.group(1).translate(arabic_digits)
        number = re.sub(r"\D", "", number)    # keep only digits
        words = int(number)

    # title and author are in the <title> : "title | author | Hindawi"
    title = ""
    author = ""
    if soup.title:
        parts = soup.title.get_text().split("|")
        parts = [p.strip() for p in parts]
        title = parts[0]
        if len(parts) > 2:
            author = parts[1]

    return epub_url, words, title, author


# ---------------------------------------------------------------
# 4. Download one epub
# ---------------------------------------------------------------
def download(url, path):
    tmp_path = path + ".part"     # temporary file
    r = get(url, stream=True)

    with open(tmp_path, "wb") as f:
        for chunk in r.iter_content(8192):
            f.write(chunk)

    # an epub is a zip file, otherwise it's probably an HTML page (login ?)
    if not zipfile.is_zipfile(tmp_path):
        os.remove(tmp_path)
        raise RuntimeError("the file is not an epub (download refused ?)")

    os.rename(tmp_path, path)


# ---------------------------------------------------------------
# 5. Main program
# ---------------------------------------------------------------
slug = "history"
target = 30
if len(sys.argv) > 1:
    slug = sys.argv[1]
if len(sys.argv) > 2:
    target = int(sys.argv[2])

theme = slug.replace(".", "_")
out = os.path.join("corpus", theme)
os.makedirs(out, exist_ok=True)

# open (or create) the metadata file
# (the author column is useful later to check that one author is not in train AND test)
meta_path = os.path.join(out, "metadata.csv")
is_new = not os.path.exists(meta_path)
meta = open(meta_path, "a", newline="", encoding="utf-8-sig")
writer = csv.writer(meta)
if is_new:
    writer.writerow(["id", "theme", "title", "author", "words", "epub_url"])

# count the epubs we already have
have = 0
for filename in os.listdir(out):
    if filename.endswith(".epub"):
        have += 1
print(theme, ":", have, "epub already here, target", target)

page = 1
seen = []                         # ids already treated (avoid repeating)
while have < target:
    ids = get_book_ids(slug, page)

    # remove the ids already seen
    new_ids = []
    for i in ids:
        if i not in seen:
            new_ids.append(i)
            seen.append(i)

    if len(new_ids) == 0:         # no more books -> stop
        break

    for book_id in new_ids:
        if have >= target:
            break

        path = os.path.join(out, book_id + ".epub")
        if os.path.exists(path):  # already downloaded
            continue

        epub_url, words, title, author = book_info(book_id)
        time.sleep(DELAY)

        # skip short books
        if words is not None and words < MIN_WORDS:
            print("  skipped", book_id, ":", words, "words (<", MIN_WORDS, ")")
            continue

        # download, if it fails print the error and go to the next book
        try:
            download(epub_url, path)
        except Exception as e:
            print("  ! failed", book_id, ":", e)
            continue

        have += 1
        writer.writerow([book_id, theme, title, author, words, epub_url])
        meta.flush()
        print("  [" + str(have) + "/" + str(target) + "]", book_id, words, "words", title)
        time.sleep(DELAY)

    page += 1
    time.sleep(DELAY)

meta.close()
print("\nDone:", have, "epub in", out)
