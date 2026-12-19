
import json
import os
import sys

from app import BASE, THEMES, UPLOADS, extraire_livre, nom_propre, titre_depuis_texte

CORPUS = os.path.join(BASE, "corpus")


def dossiers_du_theme(theme):
    return [
        d for d in (os.path.join(CORPUS, THEMES[theme]), os.path.join(CORPUS, theme))
        if os.path.isdir(d)
    ]


def convertir(theme):
    dossiers = dossiers_du_theme(theme)
    if not dossiers:
        print(f"[{theme}] aucun dossier trouvé dans corpus/ (attendu : {THEMES[theme]} ou {theme})")
        return 0, 0

    os.makedirs(os.path.join(UPLOADS, theme), exist_ok=True)
    convertis = sautes = 0

    for dossier in dossiers:
        for nom_fichier in sorted(os.listdir(dossier)):
            if not nom_fichier.lower().endswith(".epub"):
                continue

            chemin = os.path.join(dossier, nom_fichier)
            nom = os.path.splitext(nom_fichier)[0]

            try:
                texte, titre_epub = extraire_livre(chemin)
                if not texte.strip():
                    raise ValueError("livre vide")

                titre = (titre_epub or titre_depuis_texte(texte) or nom).strip()
                destination = os.path.join(UPLOADS, theme, nom_propre(titre, nom_fichier) + ".txt")

                if os.path.exists(destination):
                    sautes += 1
                    continue

                with open(destination, "w", encoding="utf-8") as out:
                    out.write(texte)
                with open(os.path.splitext(destination)[0] + ".json", "w", encoding="utf-8") as meta:
                    json.dump({"titre": titre}, meta, ensure_ascii=False, indent=2)

                convertis += 1
                print(f"[{theme}] OK  {nom_fichier} -> {os.path.basename(destination)}")

            except Exception as e:
                print(f"[{theme}] ERREUR {nom_fichier} : {e}")

    print(f"[{theme}] {convertis} converti(s), {sautes} déjà présent(s)")
    return convertis, sautes


if __name__ == "__main__":
    themes = sys.argv[1:] or list(THEMES)
    for t in themes:
        if t not in THEMES:
            sys.exit(f"Thème inconnu : {t}. Choix : {', '.join(THEMES)}")
        convertir(t)
