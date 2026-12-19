import os
import re
import json
import zipfile
import posixpath
import xml.etree.ElementTree as ET
from collections import Counter
from functools import lru_cache

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager
import nltk
import arabic_reshaper
from bidi.algorithm import get_display
from bs4 import BeautifulSoup
from PIL import features
from flask import Flask, render_template, request, redirect, url_for
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)
from wordcloud import WordCloud
#from nltk.stem.isri import ISRIStemmer

# _isri = ISRIStemmer()

#@lru_cache(maxsize=None)
#def racine(mot):
#    """Retourne la racine ISRI d'un mot arabe (avec cache pour la vitesse)."""
#    return _isri.stem(mot)
app = Flask(__name__)

BASE = os.path.dirname(os.path.abspath(__file__))
UPLOADS = os.path.join(BASE, "uploads")
PLOTS = os.path.join(BASE, "static", "plots")

# ---------- Les six thèmes ----------
THEMES = {
    "psychology": "علم_النفس",
    "economics": "اقتصاد",
    "science": "علوم",
    "politics": "سياسة",
    "history": "تاريخ",
    "travel_literature": "أدب_الرحلات",
    "science_fiction": "خيال_علمي",
    "business": "أعمال"
}

NOMS = {
    "psychology": "Psychology",
    "economics": "Economics",
    "science": "Science",
    "politics": "Politics",
    "history": "History",
    "travel_literature": "Travel Literature",
    "science_fiction": "Science Fiction",
    "business": "Business"
}

COULEURS = {
    "psychology": "#f43f5e",
    "economics": "#0ea5e9",
    "science": "#10b981",
    "politics": "#8b5cf6",
    "history": "#f59e0b",
    "travel_literature": "#06b6d4",
    "science_fiction": "#f97316",
    "business": "#ec4899"
}

os.makedirs(PLOTS, exist_ok=True)
for theme in THEMES:
    os.makedirs(os.path.join(UPLOADS, theme), exist_ok=True)


# ---------- Extraction EPUB ----------
def extraire_livre(source):
    """Retourne le texte du livre et son titre, dans l'ordre du spine EPUB."""
    ns = {
        "c": "urn:oasis:names:tc:opendocument:xmlns:container",
        "opf": "http://www.idpf.org/2007/opf",
    }
    chapitres = []

    with zipfile.ZipFile(source) as z:
        # Extraction du vrai titre depuis les métadonnées du fichier EPUB.
        titre = lire_titre_epub(z)

        chemin_opf = ET.fromstring(
            z.read("META-INF/container.xml")
        ).find(".//c:rootfile", ns).attrib["full-path"]

        opf = ET.fromstring(z.read(chemin_opf))

        manifest = {
            item.get("id"): item
            for item in opf.findall(".//opf:manifest/opf:item", ns)
        }

        for ref in opf.findall("opf:spine/opf:itemref", ns):
            item = manifest.get(ref.get("idref"))

            if item is None or item.get("media-type") not in (
                "application/xhtml+xml",
                "text/html",
            ):
                continue

            chemin = posixpath.normpath(
                posixpath.join(
                    posixpath.dirname(chemin_opf),
                    item.get("href"),
                )
            )

            if chemin not in z.namelist():
                continue

            soup = BeautifulSoup(z.read(chemin), "html.parser")

            for element in soup.select("script, style, nav, header, footer"):
                element.decompose()

            textes = (
                element.get_text(" ", strip=True)
                for element in soup.find_all(["h1", "h2", "h3", "h4", "p"])
            )
            contenu = "\n\n".join(t for t in textes if len(t) > 2)

            if contenu:
                chapitres.append(
                    f"\n\n========== CHAPITRE {len(chapitres) + 1} ==========\n\n{contenu}"
                )

    return "\n".join(chapitres), titre


# ---------- Prétraitement ----------
EXTRA = """هنداوي مؤسسة الناشر ترجمة مراجعة تأليف كانت يكون يمكن تكون عندما وقد فقد وفي انها لان انه ان كان يكن
وهي وهو كما حيث ذلك هذه هذا تلك هناك هنا كل بعض احد اخرى اخري ايضا فقط جدا اما لكن بل ثم بعد قبل بين
عند منذ حول خلال وكانت وليس يتم ولقد ولم كانوا وانما وهكذا""".split()

CHAPITRE = re.compile(r"^=+\s*CHAPITRE\s+\d+\s*=+$", re.MULTILINE)
PARASITE = re.compile(
    r"هنداوي|hindawi|https?://|www\.|@|حقوق النشر|جميع الحقوق|الترقيم الدولي|تصميم الغلاف|قائمة الصور|قائمة الجداول",
    re.I,
)
TOK = nltk.RegexpTokenizer(r"[\u0621-\u064A]+")


def normaliser(t):
    t = re.sub(r"[\u064B-\u0652\u0670]", "", t).replace("\u0640", "")
    t = re.sub("[إأآٱ]", "ا", t)
    return t.replace("ى", "ي").replace("ة", "ه")


@lru_cache(maxsize=1)
def mots_vides():
    try:
        liste = stopwords.words("arabic")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        liste = stopwords.words("arabic")

    return {normaliser(w) for w in list(liste) + EXTRA}


def tokeniser(texte):
    t = CHAPITRE.sub(" ", texte)
    t = "\n".join(l for l in t.split("\n") if not PARASITE.search(l))
    t = re.sub(r"https?://\S+", " ", normaliser(t))
    t = re.sub(r"[^\u0621-\u064A\s]", " ", t)

    vides = mots_vides()
    return [w for w in TOK.tokenize(t) if w not in vides and len(w) >= 2]


# ---------- Gestion des corpus ----------
def fichiers(theme):
    dossier = os.path.join(UPLOADS, theme)
    if not os.path.isdir(dossier):
        return []

    return sorted(
        f for f in os.listdir(dossier)
        if f.lower().endswith(".txt")
    )


def nom_propre(titre, nom_original):
    """Nettoie le titre pour qu'il puisse être utilisé comme nom de fichier."""
    titre = (titre or "").strip()
    titre = re.sub(r'[\\/:*?"<>|\x00-\x1f]', " ", titre)
    titre = re.sub(r"\s+", " ", titre).strip(" ._-")

    if not titre:
        titre = os.path.splitext(os.path.basename(nom_original))[0]

    return titre[:120] or "Livre"


def titre_depuis_texte(texte):
    """Cherche un titre probable dans les premières lignes d'un fichier TXT."""
    lignes = [re.sub(r"\s+", " ", ligne).strip() for ligne in texte.splitlines()]

    for ligne in lignes[:20]:
        ligne = ligne.strip(" -*_=#")

        if (
            3 <= len(ligne) <= 120
            and not re.match(r"^(الفصل|الباب|chapter)\b", ligne, re.I)
            and not re.fullmatch(r"[\d\W_]+", ligne)
        ):
            return ligne

    return ""


def lire_titre_epub(archive):
    """Lit le vrai titre dans les métadonnées EPUB (élément dc:title / title)."""
    ns = {
        "c": "urn:oasis:names:tc:opendocument:xmlns:container",
    }

    container = ET.fromstring(archive.read("META-INF/container.xml"))
    rootfile = container.find(".//c:rootfile", ns)

    if rootfile is None:
        return ""

    chemin_opf = rootfile.attrib.get("full-path")
    if not chemin_opf:
        return ""

    opf = ET.fromstring(archive.read(chemin_opf))

    # Priorité à dc:title, puis à tout élément dont le nom local est "title".
    for element in opf.iter():
        if element.tag.split("}")[-1].lower() == "title":
            if element.text and element.text.strip():
                return re.sub(r"\s+", " ", element.text).strip()

    return ""


def lire_titre_enregistre(chemin_txt, texte):
    """Récupère le titre sauvegardé ; sinon tente de le retrouver dans le texte."""
    chemin_meta = os.path.splitext(chemin_txt)[0] + ".json"

    if os.path.isfile(chemin_meta):
        try:
            with open(chemin_meta, encoding="utf-8") as fichier_meta:
                donnees = json.load(fichier_meta)
            titre = donnees.get("titre", "")
            if titre:
                return titre
        except (OSError, json.JSONDecodeError):
            pass

    # Compatibilité avec les anciens TXT importés avant cette modification.
    return titre_depuis_texte(texte) or os.path.splitext(os.path.basename(chemin_txt))[0]


@lru_cache(maxsize=1)
def corpus():
    livres = []

    for theme in THEMES:
        for fichier in fichiers(theme):
            chemin = os.path.join(UPLOADS, theme, fichier)

            with open(chemin, encoding="utf-8") as fh:
                brut = fh.read()

            tokens = tokeniser(brut)
            titre = lire_titre_enregistre(chemin, brut)

            if tokens:
                livres.append({
                    "theme": theme,
                    "nom": titre,
                    "titre": titre,
                    "fichier": fichier,
                    "brut": brut,
                    "tokens": tokens,
                })

    return livres


def tokens_theme(theme):
    return [
        mot
        for livre in corpus()
        if livre["theme"] == theme
        for mot in livre["tokens"]
    ]


def ar(mot):
    """Prépare l'affichage arabe dans Matplotlib."""
    if matplotlib.__version_info__ >= (3, 11):
        return mot
    return get_display(arabic_reshaper.reshape(mot))


def ar_nuage(mot):
    """Prépare l'affichage arabe dans WordCloud."""
    return mot if features.check("raqm") else get_display(arabic_reshaper.reshape(mot))


@app.context_processor
def commun():
    return {"NOMS": NOMS}


def vide():
    return render_template(
        "message.html",
        titre="Corpus incomplet",
        texte="Chargez des livres dans les six thèmes depuis la page d’accueil.",
    )


def pret():
    # Chaque thème doit contenir au moins un livre exploitable.
    return all(tokens_theme(theme) for theme in THEMES)


# ---------- Routes principales ----------
@app.route("/")
def index():
    return render_template(
        "index.html",
        nb={theme: len(fichiers(theme)) for theme in THEMES},
        erreurs=request.args.get("erreurs", 0, int),
        current_page="home",
    )


@app.route("/upload/<theme>", methods=["POST"])
def upload(theme):
    if theme not in THEMES:
        return redirect(url_for("index"))

    erreurs = 0

    for fichier in request.files.getlist("files"):
        nom_fichier = os.path.basename(fichier.filename.replace("\\", "/"))
        nom, ext = os.path.splitext(nom_fichier)

        if not nom_fichier:
            continue

        try:
            if ext.lower() == ".epub":
                # 1. Extraire le contenu du livre.
                texte, titre_epub = extraire_livre(fichier.stream)

                # 2. Le titre des métadonnées EPUB est prioritaire.
                titre = titre_epub or titre_depuis_texte(texte)

            elif ext.lower() == ".txt":
                texte = fichier.read().decode("utf-8-sig")
                titre = titre_depuis_texte(texte)

            else:
                continue

            if not texte.strip():
                raise ValueError("Livre vide")

            # Si aucun titre n'est trouvé, on conserve le nom d'origine en dernier recours.
            titre = (titre or nom).strip()
            nom_livre = nom_propre(titre, nom_fichier)

            dossier = os.path.join(UPLOADS, theme)
            base = nom_livre
            destination = os.path.join(dossier, base + ".txt")

            # Gérer les doublons sans écraser un livre déjà importé.
            numero = 2
            while os.path.exists(destination):
                destination = os.path.join(dossier, f"{base} ({numero}).txt")
                numero += 1

            # 3. Enregistrer le texte.
            with open(destination, "w", encoding="utf-8") as out:
                out.write(texte)

            # 4. Enregistrer le vrai titre séparément, sans le modifier.
            chemin_meta = os.path.splitext(destination)[0] + ".json"
            with open(chemin_meta, "w", encoding="utf-8") as fichier_meta:
                json.dump(
                    {"titre": titre},
                    fichier_meta,
                    ensure_ascii=False,
                    indent=2,
                )

        except Exception as e:
            print("Erreur :", fichier.filename, e)
            erreurs += 1

    corpus.cache_clear()
    return redirect(url_for("index", erreurs=erreurs))


@app.route("/vider", methods=["POST"])
def vider():
    for theme in THEMES:
        for fichier in fichiers(theme):
            chemin = os.path.join(UPLOADS, theme, fichier)
            os.remove(chemin)

            # Supprimer aussi les métadonnées du livre correspondant.
            chemin_meta = os.path.splitext(chemin)[0] + ".json"
            if os.path.isfile(chemin_meta):
                os.remove(chemin_meta)

    corpus.cache_clear()
    return redirect(url_for("index"))


# ---------- Analyse et statistiques ----------
@app.route("/analyze")
def analyze():
    if not pret():
        return vide()

    stats = {}

    for theme in THEMES:
        livres = [livre for livre in corpus() if livre["theme"] == theme]
        tokens = tokens_theme(theme)
        freq = Counter(tokens)

        stats[theme] = {
            "livres": len(livres),
            "avant": sum(len(livre["brut"].split()) for livre in livres),
            "apres": len(tokens),
            "vocab": len(freq),
            "ex_avant": " ".join(livres[0]["brut"].split()[:30]),
            "ex_apres": " ".join(livres[0]["tokens"][:30]),
            "top": freq.most_common(30),
            "bigrammes": Counter(nltk.bigrams(tokens)).most_common(15),
            "hapax": [mot for mot, compte in freq.items() if compte == 1][:30],
            # Détail de chaque livre pour afficher son vrai nom dans les statistiques.
            "details_livres": [
                {
                    "nom": livre["nom"],
                    "avant": len(livre["brut"].split()),
                    "apres": len(livre["tokens"]),
                    "vocab": len(set(livre["tokens"])),
                }
                for livre in livres
            ],
        }

    return render_template(
        "analysis.html",
        stats=stats,
        current_page="stats",
    )


@app.route("/lexical")
def lexical():
    if not pret():
        return vide()

    lignes = []

    for livre in corpus():
        freq = Counter(livre["tokens"])
        lignes.append({
            "theme": livre["theme"],
            "nom": livre["nom"],
            "taille": len(livre["tokens"]),
            "vocab": len(freq),
            "richesse": round(len(livre["tokens"]) / len(freq), 2) if freq else 0,
            "hapax": sum(compte == 1 for compte in freq.values()),
        })

    # Un terme représentatif par thème pour comparer les fréquences.
    mots = [
        "النفس",
        "الاقتصاد",
        "العلم",
        "السياس",
        "التاريخ",
        "الرحلات",
    ]

    frequences = {
        theme: Counter(tokens_theme(theme))
        for theme in THEMES
    }

    comparaison = [
        (mot, [frequences[theme][mot] for theme in THEMES])
        for mot in mots
    ]

    return render_template(
        "lexical.html",
        lignes=lignes,
        comparaison=comparaison,
        current_page="lexical",
    )


# ---------- Concordance ----------
@app.route("/concordance")
def concordance():
    livres = corpus()

    if not livres:
        return vide()

    i = min(max(request.args.get("livre", 0, int), 0), len(livres) - 1)
    mot = normaliser(request.args.get("mot", "النفس").strip())
    mot2 = normaliser(request.args.get("mot2", "العقل").strip())
    tokens = livres[i]["tokens"]

    positions = [p for p, w in enumerate(tokens) if w == mot]
    lignes = [
        (
            " ".join(tokens[max(0, p - 6):p]),
            " ".join(tokens[p + 1:p + 7]),
        )
        for p in positions[:20]
    ]

    contextes = {}
    for gauche, centre, droite in zip(tokens, tokens[1:], tokens[2:]):
        contextes.setdefault(centre, Counter())[(gauche, droite)] += 1

    cible = contextes.get(mot, Counter())
    similaires = Counter({
        w: len(cible.keys() & c.keys())
        for w, c in contextes.items()
        if w != mot
    })
    similaires = [w for w, n in similaires.most_common(10) if n]
    communs = list(cible.keys() & contextes.get(mot2, Counter()).keys())[:10]

    plt.figure(figsize=(12, 3))

    for y, m in enumerate([mot, mot2]):
        x = [p for p, w in enumerate(tokens) if w == m]
        plt.plot(x, [y] * len(x), "|", markersize=25)

    plt.yticks([0, 1], [ar(mot), ar(mot2)])
    plt.ylim(-0.5, 1.5)
    plt.xlim(0, max(1, len(tokens)))
    plt.title("Dispersion des mots dans le livre")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS, "dispersion.png"), dpi=150)
    plt.close()

    return render_template(
        "concordance.html",
        livres=livres,
        i=i,
        mot=mot,
        mot2=mot2,
        total=len(positions),
        lignes=lignes,
        similaires=similaires,
        communs=communs,
        v=f"{i}-{mot}-{mot2}",
        current_page="concordance",
    )




# ---------- CLASSIFICATION : 3 REPRESENTATIONS ET 5 CLASSIFIEURS ----------

@app.route("/classification")
def classification():

    import numpy as np

    from sklearn.feature_extraction.text import (
        CountVectorizer,
        TfidfVectorizer
    )

    from sklearn.model_selection import train_test_split

    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression

    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix
    )

    from gensim.models import Word2Vec,FastText
    from sklearn.preprocessing import StandardScaler

    livres = corpus()

    # --------------------------------------------------
    # 1. GROUPES ET REPRESENTATIONS TEXTUELLES
    # --------------------------------------------------

    GROUPES = {
        "Comptage de mots": ["science", "politics"],
        "TF-IDF": ["economics", "psychology"],
        "Word2Vec": ["science_fiction", "history"],
        "FastText + TF-IDF": ["travel_literature", "business"],
    }

    # --------------------------------------------------
    # 2. VERIFICATION DU CORPUS
    # --------------------------------------------------

    insuffisants = {}

    for methode, themes_groupe in GROUPES.items():

        for theme in themes_groupe:

            nombre = sum(
                livre["theme"] == theme
                for livre in livres
            )

            if nombre < 5:
                insuffisants[NOMS[theme]] = nombre

    if insuffisants:

        details = ", ".join(
            f"{nom}: {nombre}/5"
            for nom, nombre in insuffisants.items()
        )

        return render_template(
            "message.html",
            titre="Pas assez de livres",
            texte=(
                "Il faut au moins 5 livres par thème "
                "pour effectuer la classification. "
                + details
            )
        )

    # --------------------------------------------------
    # 3. LES CINQ CLASSIFIEURS
    # --------------------------------------------------

    def creer_modeles():

        return {
            "SVM": SVC(
                kernel="linear",
                C=1
            ),

            "Arbre de décision": DecisionTreeClassifier(
                random_state=42
            ),

            "Forêt aléatoire": RandomForestClassifier(
                n_estimators=100,
                random_state=42
            ),

            "KNN": KNeighborsClassifier(
                n_neighbors=3,
                metric="cosine",
                weights="distance",
                algorithm="brute"
            ),

            "Régression logistique": LogisticRegression(
                max_iter=2000,
                random_state=42
            )
        }

    # --------------------------------------------------
    # 4. INITIALISATION DES RESULTATS
    # --------------------------------------------------

    resultats = {}
    meilleurs = {}
    matrices = {}
    predictions = {}
    representations = {}

    # --------------------------------------------------
    # 5. TRAITEMENT DES TROIS GROUPES
    # --------------------------------------------------

    for methode, themes_groupe in GROUPES.items():

        # Sélection des livres des deux thèmes
        livres_groupe = [
            livre for livre in livres
            if livre["theme"] in themes_groupe
        ]

        # Documents, classes et vrais titres des livres
        docs = [
            livre["tokens"]
            for livre in livres_groupe
        ]

        y = [
            livre["theme"]
            for livre in livres_groupe
        ]

        noms_livres = [
            livre["nom"]
            for livre in livres_groupe
        ]

        # --------------------------------------------------
        # 6. SEPARATION ENTRAINEMENT / TEST
        # --------------------------------------------------

        tr, te = train_test_split(
            np.arange(len(docs)),
            test_size=0.20,
            random_state=42,
            stratify=y
        )

        y_train = [y[i] for i in tr]
        y_test = [y[i] for i in te]

        # --------------------------------------------------
        # 7. REPRESENTATION TEXTUELLE
        # --------------------------------------------------

        # A. COMPTAGE DE MOTS : SCIENCE ET POLITIQUE

        if methode == "Comptage de mots":

            vectoriseur = CountVectorizer(
                lowercase=False,
                max_features=10000,
                token_pattern=r"(?u)\b\w+\b"
            )

            X_train = vectoriseur.fit_transform([
                " ".join(docs[i]) for i in tr
            ])

            X_test = vectoriseur.transform([
                " ".join(docs[i]) for i in te
            ])

            dimensions = X_train.shape[1]

        # B. TF-IDF : ECONOMIE ET PSYCHOLOGIE

        elif methode == "TF-IDF":

            vectoriseur = TfidfVectorizer(
                lowercase=False,
                max_features=10000,
                token_pattern=r"(?u)\b\w+\b"
            )

            X_train = vectoriseur.fit_transform([
                " ".join(docs[i]) for i in tr
            ])

            X_test = vectoriseur.transform([
                " ".join(docs[i]) for i in te
            ])

            dimensions = X_train.shape[1]

        # C. WORD2VEC : TRAVEL LITERATURE ET HISTOIRE

        elif methode == "Word2Vec":

            # Apprentissage Word2Vec sur les livres
            # d'entraînement uniquement.

            w2v = Word2Vec(
                sentences=[docs[i] for i in tr],
                vector_size=100,
                window=5,
                min_count=5,
                workers=4,
                sg=1,
                seed=42,
                epochs=20
            )

            # Transformer chaque livre en vecteur moyen

            def representation_word2vec(tokens):

                vecteurs = [
                    w2v.wv[mot]
                    for mot in tokens
                    if mot in w2v.wv
                ]

                if not vecteurs:
                    return np.zeros(100)

                return np.mean(vecteurs, axis=0)

            X_train = np.array([
                representation_word2vec(docs[i])
                for i in tr
            ])

            X_test = np.array([
                representation_word2vec(docs[i])
                for i in te
            ])

            dimensions = X_train.shape[1]
        # D. FASTTEXT + TF-IDF : TRAVEL LITERATURE ET HISTOIRE

        elif methode == "FastText + TF-IDF":

            # FastText appris sur les livres d'entraînement uniquement.
            # Les n-grammes de caractères (3 à 6) donnent un vecteur
            # même à un mot absent du vocabulaire (anti-OOV).

            ft = FastText(
                sentences=[docs[i] for i in tr],
                vector_size=100,
                window=5,
                min_count=5,
                min_n=3,
                max_n=6,
                sg=1,
                seed=42,
                epochs=10,
                workers=4
            )

            # IDF calculé sur les livres d'entraînement uniquement.
            tfidf = TfidfVectorizer(analyzer=lambda doc: doc)
            tfidf.fit([docs[i] for i in tr])

            idf = dict(zip(tfidf.get_feature_names_out(), tfidf.idf_))
            idf_inconnu = float(tfidf.idf_.max())

            def representation_fasttext_tfidf(tokens):

                if not tokens:
                    return np.zeros(ft.vector_size)

                tf = Counter(tokens)
                mots = list(tf)

                poids = np.array([
                    tf[m] * idf.get(m, idf_inconnu)
                    for m in mots
                ])

                vecteurs = np.array([ft.wv[m] for m in mots])

                return (poids[:, None] * vecteurs).sum(axis=0) / poids.sum()

            X_train = np.array([
                representation_fasttext_tfidf(docs[i])
                for i in tr
            ])

            X_test = np.array([
                representation_fasttext_tfidf(docs[i])
                for i in te
            ])

            dimensions = X_train.shape[1]
        # --------------------------------------------------
        # 8. INITIALISATION DES RESULTATS DU GROUPE
        # --------------------------------------------------

        resultats[methode] = {}
        matrices[methode] = {}
        predictions[methode] = {}

        # --------------------------------------------------
        # 9. ENTRAINEMENT DES CINQ CLASSIFIEURS
        # --------------------------------------------------

        for nom_modele, modele in creer_modeles().items():

            modele.fit(X_train, y_train)

            pred = modele.predict(X_test)

            # Calcul des métriques

            resultats[methode][nom_modele] = {

                "accuracy": accuracy_score(
                    y_test, pred
                ),

                "precision": precision_score(
                    y_test,
                    pred,
                    average="macro",
                    zero_division=0
                ),

                "recall": recall_score(
                    y_test,
                    pred,
                    average="macro",
                    zero_division=0
                ),

                "f1": f1_score(
                    y_test,
                    pred,
                    average="macro",
                    zero_division=0
                )
            }

            # Matrice de confusion 2 x 2

            matrices[methode][nom_modele] = (
                confusion_matrix(
                    y_test,
                    pred,
                    labels=themes_groupe
                ).tolist()
            )

            # Prédictions avec les vrais noms EPUB

            predictions[methode][nom_modele] = [

                {
                    "nom": noms_livres[te[j]],

                    "reel": NOMS[y_test[j]],

                    "prediction": NOMS[pred[j]],

                    "correct": y_test[j] == pred[j]
                }

                for j in range(len(te))
            ]

        # --------------------------------------------------
        # 10. IDENTIFICATION DU MEILLEUR CLASSIFIEUR
        # --------------------------------------------------

        meilleurs[methode] = max(
            resultats[methode],
            key=lambda nom: resultats[methode][nom]["f1"]
        )

        # --------------------------------------------------
        # 11. INFORMATIONS SUR LA REPRESENTATION
        # --------------------------------------------------

        representations[methode] = {

            "themes": themes_groupe,

            "train": len(tr),

            "test": len(te),

            "dimensions": dimensions
        }

    # --------------------------------------------------
    # 12. AFFICHAGE DES RESULTATS
    # --------------------------------------------------

    return render_template(
        "classification.html",

        resultats=resultats,

        meilleurs=meilleurs,

        matrices=matrices,

        predictions=predictions,

        representations=representations,

        groupes=GROUPES,

        themes=THEMES,

        noms=NOMS,

        current_page="classification"
    )



# ---------- Histogrammes et nuages de mots ----------
@app.route("/histogramme")
def histogramme():
    if not pret():
        return vide()

    police = matplotlib.font_manager.findfont("DejaVu Sans")
    images = []

    for theme in THEMES:
        freq = Counter(tokens_theme(theme))
        top = freq.most_common(20)

        plt.figure(figsize=(12, 5))
        plt.bar(
            [ar(mot) for mot, _ in top],
            [compte for _, compte in top],
            color=COULEURS[theme],
        )
        plt.title(f"Les 20 mots les plus fréquents : {NOMS[theme]}")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(
            os.path.join(PLOTS, f"freq_{theme}.png"),
            dpi=150,
        )
        plt.close()

        if freq:
            WordCloud(
                font_path=police,
                width=1200,
                height=600,
                background_color="white",
            ).generate_from_frequencies(
                {
                    ar_nuage(mot): compte
                    for mot, compte in freq.most_common(200)
                }
            ).to_file(
                os.path.join(PLOTS, f"nuage_{theme}.png")
            )

        images.extend([
            f"freq_{theme}.png",
            f"nuage_{theme}.png",
        ])

    total_tokens = sum(len(tokens_theme(theme)) for theme in THEMES)

    return render_template(
        "histogramme.html",
        images=images,
        v=total_tokens,
        current_page="histogramme",
    )


if __name__ == "__main__":
    app.run(debug=True)
