"""Download fables from Wikisource into a JSONL file.

Supports multiple authors (La Fontaine, Florian, Houdar de la Motte, Coupey,
Lachambeaudie, Viennet, Le Bailly).
Downloads only the raw text — morals and intentions are added separately by
annotate_fables.py.

Output format (one JSON per line):
    {"auteur": "La Fontaine", "titre": "...", "livre": "...", "texte": "..."}

Usage:
    python -u -m src.prepare_fables [--author lafontaine|florian|lamotte|coupey|lachambeaudie|viennet|lebailly|all]
"""

import argparse
import html as htmlmod
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


OUTPUT_PATH = Path("data/stage3/fables.jsonl")
BASE_URL = "https://fr.wikisource.org/w/api.php"

# ---------------------------------------------------------------------------
# La Fontaine — Fables (éd. 1874), 241 fables across 12 books
# ---------------------------------------------------------------------------

LAFONTAINE_EDITION = "Fables_de_La_Fontaine_(éd._1874)"

LAFONTAINE_FABLES = {
    "Livre I": [
        "La Cigale et la Fourmi",
        "Le Corbeau et le Renard",
        "La Grenouille qui se veut faire aussi grosse que le Bœuf",
        "Les deux Mulets",
        "Le Loup et le Chien",
        "La Génisse, la Chèvre et la Brebis, en société avec le Lion",
        "La Besace",
        "L'Hirondelle et les petits Oiseaux",
        "Le Rat de Ville, et le Rat des Champs",
        "Le Loup et l'Agneau",
        "L'Homme et son Image",
        "Le Dragon à plusieurs têtes, et le Dragon à plusieurs queues",
        "Les Voleurs et l'Âne",
        "Simonide préservé par les Dieux",
        "La Mort et le Malheureux",
        "La Mort et le Bûcheron",
        "L'Homme entre deux âges, et ses deux Maîtresses",
        "Le Renard et la Cigogne",
        "L'Enfant et le Maître d'école",
        "Le Coq et la Perle",
        "Les Frelons et les Mouches à miel",
        "Le Chêne et le Roseau",
    ],
    "Livre II": [
        "Contre ceux qui ont le goût difficile",
        "Conseil tenu par les Rats",
        "Le Loup plaidant contre le Renard par-devant le Singe",
        "Les deux Taureaux et une Grenouille",
        "La Chauve-souris et les deux Belettes",
        "L'Oiseau blessé d'une flèche",
        "La Lice et sa Compagne",
        "L'Aigle et l'Escarbot",
        "Le Lion et le Moucheron",
        "L'Âne chargé d'éponges, et l'Âne chargé de sel",
        "Le Lion et le Rat",
        "La Colombe et la Fourmi",
        "L'Astrologue qui se laisse tomber dans un puits",
        "Le Lièvre et les Grenouilles",
        "Le Coq et le Renard",
        "Le Corbeau voulant imiter l'Aigle",
        "Le Paon se plaignant à Junon",
        "La Chatte métamorphosée en Femme",
        "Le Lion et l'Âne chassant",
        "Testament expliqué par Ésope",
    ],
    "Livre III": [
        "Le Meunier, son Fils, et l'Âne",
        "Les Membres et l'Estomac",
        "Le Loup devenu Berger",
        "Les Grenouilles qui demandent un Roi",
        "Le Renard et le Bouc",
        "L'Aigle, la Laie et la Chatte",
        "L'Ivrogne et sa femme",
        "La Goutte et l'Araignée",
        "Le Loup et la Cigogne",
        "Le Lion abattu par l'Homme",
        "Le Renard et les Raisins",
        "Le Cygne et le Cuisinier",
        "Les Loups et les Brebis",
        "Le Lion devenu vieux",
        "Philomèle et Progné",
        "La Femme noyée",
        "La Belette entrée dans un Grenier",
        "Le Chat et le vieux Rat",
    ],
    "Livre IV": [
        "Le Lion amoureux",
        "Le Berger et la Mer",
        "La Mouche et la Fourmi",
        "Le Jardinier et son Seigneur",
        "L'Âne et le petit Chien",
        "Le Combat des Rats et des Belettes",
        "Le Singe et le Dauphin",
        "L'Homme et l'Idole de bois",
        "Le Geai paré des plumes du Paon",
        "Le Chameau et les Bâtons flottants",
        "La Grenouille et le Rat",
        "Tribut envoyé par les Animaux à Alexandre",
        "Le Cheval s'étant voulu venger du Cerf",
        "Le Renard et le Buste",
        "Le Loup, la Chèvre et le Chevreau",
        "Le Loup, la Mère et l'Enfant",
        "Parole de Socrate",
        "Le Vieillard et ses Enfants",
        "L'Oracle et l'Impie",
        "L'Avare qui a perdu son trésor",
        "L'œil du Maître",
        "L'Alouette et ses petits, avec le Maître d'un champ",
    ],
    "Livre V": [
        "Le Bûcheron et Mercure",
        "Le Pot de terre et le Pot de fer",
        "Le petit Poisson et le Pêcheur",
        "Les Oreilles du Lièvre",
        "Le Renard ayant la queue coupée",
        "La Vieille et les deux Servantes",
        "Le Satyre et le Passant",
        "Le Cheval et le Loup",
        "Le Laboureur et ses enfants",
        "La Montagne qui accouche",
        "La Fortune et le jeune Enfant",
        "Les Médecins",
        "La Poule aux œufs d'or",
        "L'Âne portant des reliques",
        "Le Cerf et la Vigne",
        "Le Serpent et la Lime",
        "Le Lièvre et la Perdrix",
        "L'Aigle et le Hibou",
        "Le Lion s'en allant en guerre",
        "L'Ours et les deux Compagnons",
        "L'Âne vêtu de la peau du Lion",
    ],
    "Livre VI": [
        "Le Pâtre et le Lion",
        "Le Lion et le Chasseur",
        "Phébus et Borée",
        "Jupiter et le Métayer",
        "Le Cochet, le Chat et le Souriceau",
        "Le Renard, le Singe, et les Animaux",
        "Le Mulet se vantant de sa généalogie",
        "Le Vieillard et l'Âne",
        "Le Cerf se voyant dans l'eau",
        "Le Lièvre et la Tortue",
        "L'Âne et ses Maîtres",
        "Le Soleil et les Grenouilles",
        "Le Villageois et le Serpent",
        "Le Lion malade et le Renard",
        "L'Oiseleur, l'Autour et l'Alouette",
        "Le Cheval et l'Âne",
        "Le Chien qui lâche sa proie pour l'ombre",
        "Le Charretier embourbé",
        "Le Charlatan",
        "La Discorde",
        "La jeune Veuve",
    ],
    "Livre VII": [
        "Les Animaux malades de la peste",
        "Le mal Marié",
        "Le Rat qui s'est retiré du monde",
        "Le Héron",
        "La Fille",
        "Les Souhaits",
        "La Cour du Lion",
        "Les Vautours et les Pigeons",
        "Le Coche et la Mouche",
        "La Laitière et le Pot au lait",
        "Le Curé et le Mort",
        "L'homme qui court après la Fortune, et l'homme qui l'attend dans son lit",
        "Les deux Coqs",
        "L'ingratitude et l'injustice des hommes envers la Fortune",
        "Les Devineresses",
        "Le Chat, la Belette, et le petit Lapin",
        "La Tête et la Queue du Serpent",
        "Un Animal dans la Lune",
    ],
    "Livre VIII": [
        "La Mort et le Mourant",
        "Le Savetier et le Financier",
        "Le Lion, le Loup et le Renard",
        "Le Pouvoir des Fables",
        "L'Homme et la Puce",
        "Les Femmes et le Secret",
        "Le Chien qui porte à son cou le dîné de son Maître",
        "Le Rieur et les Poissons",
        "Le Rat et l'Huître",
        "L'Ours et l'Amateur des Jardins",
        "Les deux Amis",
        "Le Cochon, la Chèvre et le Mouton",
        "Tircis et Amarante",
        "Les Obsèques de la Lionne",
        "Le Rat et l'Éléphant",
        "L'Horoscope",
        "L'Âne et le Chien",
        "Le Bassa et le Marchand",
        "L'Avantage de la Science",
        "Jupiter et le Tonnerre",
        "Le Faucon et le Chapon",
        "Le Chat et le Rat",
        "Le Torrent et la Rivière",
        "L'Éducation",
        "Les deux Chiens et l'Âne mort",
        "Démocrite et les Abdéritains",
        "Le Loup et le Chasseur",
    ],
    "Livre IX": [
        "Le Dépositaire infidèle",
        "Les deux Pigeons",
        "Le Singe et le Léopard",
        "Le Gland et la Citrouille",
        "L'Écolier, le Pédant, et le Maître d'un jardin",
        "Le Statuaire et la Statue de Jupiter",
        "La Souris métamorphosée en fille",
        "Le Fou qui vend la Sagesse",
        "L'Huître et les Plaideurs",
        "Le Loup et le Chien maigre",
        "Rien de trop",
        "Le Cierge",
        "Jupiter et le Passager",
        "Le Chat et le Renard",
        "Le Mari, la Femme, et le Voleur",
        "Le Trésor et les deux Hommes",
        "Le Singe et le Chat",
        "Le Milan et le Rossignol",
        "Le Berger et son troupeau",
    ],
    "Livre X": [
        "Les deux Rats, le Renard, et l'Œuf",
        "L'Homme et la Couleuvre",
        "La Tortue et les deux Canards",
        "Les Poissons et le Cormoran",
        "L'Enfouisseur et son Compère",
        "Le Loup et les Bergers",
        "L'Araignée et l'Hirondelle",
        "La Perdrix et les Coqs",
        "Le Chien à qui on a coupé les oreilles",
        "Le Berger et le Roi",
        "Les Poissons et le Berger qui joue de la flûte",
        "Les deux Perroquets, le Roi et son fils",
        "La Lionne et l'Ourse",
        "Les deux Aventuriers et le Talisman",
        "Les Lapins",
        "Le Marchand, le Gentilhomme, le Pâtre et le Fils de Roi",
    ],
    "Livre XI": [
        "Le Lion",
        "Les Dieux Voulant Instruire un Fils de Jupiter",
        "Le Fermier, le Chien, et le Renard",
        "Le songe d'un habitant du Mogol",
        "Le Lion, le Singe, et les deux Ânes",
        "Le Loup, et le Renard",
        "Le Paysan du Danube",
        "Le Vieillard et les trois jeunes Hommes",
        "Les Souris et le Chat-huant",
    ],
    "Livre XII": [
        "Les Compagnons d'Ulysse",
        "Le Chat et les deux Moineaux",
        "Le Thésauriseur et le Singe",
        "Les deux Chèvres",
        "Le vieux Chat et la jeune Souris",
        "Le Cerf malade",
        "La Chauve-Souris, le Buisson, et le Canard",
        "La Querelle des Chiens et des Chats, et celle des Chats et des Souris",
        "Le Loup et le Renard",
        "L'Écrevisse et sa Fille",
        "L'Aigle et la Pie",
        "Le Milan, le Roi, et le Chasseur",
        "Le Renard, les Mouches, et le Hérisson",
        "L'Amour et la Folie",
        "Le Corbeau, la Gazelle, la Tortue, et le Rat",
        "La Forêt et le Bûcheron",
        "Le Renard, le Loup, et le Cheval",
        "Le Renard et les Poulets d'Inde",
        "Le Singe",
        "Le Philosophe Scythe",
        "L'Éléphant, et le Singe de Jupiter",
        "Un Fou et un Sage",
        "Le Renard Anglais",
        "Le Soleil et les Grenouilles",
        "La Ligue des Rats",
        "Daphnis et Alcimadure",
        "Jupiter et les Deux Tonneaux",
        "Le Juge Arbitre, l'Hospitalier et le Solitaire",
    ],
}

# URL slug overrides for fables whose Wikisource URL doesn't match the title
LAFONTAINE_SLUG_OVERRIDES = {
    "Les Dieux Voulant Instruire un Fils de Jupiter": "Pour_Monseigneur_le_Duc_du_Maine",
    "Les Lapins": "Discours_à_Monsieur_le_Duc_de_La_Rochefoucauld",
    "Le Thésauriseur et le Singe": "Du_Thésauriseur_et_du_Singe",
    "Le Loup et le Renard": "Le_Loup_et_le_Renard_(Livre_XII)",
    "Le Soleil et les Grenouilles": "Le_Soleil_et_les_Grenouilles_(XII)",
    "Le Chameau et les Bâtons flottants": "Le_Chameau_et_les_Bâtons_flottants",
}

# ---------------------------------------------------------------------------
# Florian — Fables (éd. 1838), 113 fables across 5 books
# Titles validated against Wikisource API (allpages query)
# Edition: Fables_de_Florian_(1838)/book_num/title
# Note: titles use typographic apostrophe (U+2019) on Wikisource
# ---------------------------------------------------------------------------

FLORIAN_EDITION = "Fables_de_Florian_(1838)"

FLORIAN_FABLES = {
    "Livre I": [
        "La Carpe et les Carpillons",
        "La Coquette et l'Abeille",
        "La Fable et la Vérité",
        "La Mort",
        "La Taupe et les Lapins",
        "Le Bœuf, le Cheval et l'Âne",
        "Le Calife",
        "Le Chat et la Lunette",
        "Le Chat et le Miroir",
        "Le Chien et le Chat",
        "Le Jeune Homme et le Vieillard",
        "Le Lierre et le Thym",
        "Le Roi et les Deux Bergers",
        "Le Rossignol et le Prince",
        "Le Vacher et le Garde-Chasse",
        "Les Deux Jardiniers",
        "Les Deux Voyageurs",
        "Les Serins et le Chardonneret",
        "L'Aveugle et le Paralytique",
        "L'Enfant et le Dattiers",
        "L'Éléphant blanc",
        "Pandore",
    ],
    "Livre II": [
        "La Brebis et le Chien",
        "La Jeune Poule et le Vieux Renard",
        "La Mère, l'Enfant et les Sarigues",
        "La Pie et la Colombe",
        "Le Bon Homme et le Trésor",
        "Le Bouvreuil et le Corbeau",
        "Le Chat et le Moineau",
        "Le Cheval et le Poulain",
        "Le Château de cartes",
        "Le Danseur de corde et le Balancier",
        "Le Grillon",
        "Le Linot",
        "Le Phénix",
        "Le Roi de Perse",
        "Le Singe qui montre la lanterne magique",
        "Le Troupeau de Colas",
        "Le Vieux Arbre et le Jardinier",
        "Les Deux Chats",
        "Les Deux Persans",
        "L'Enfant et le Miroir",
        "L'Éducation du lion",
        "Myson",
    ],
    "Livre III": [
        "Hercule au ciel",
        "La Balance de Minos",
        "Le Dervis, la Corneille et le Faucon",
        "Le Hibou, le Chat, l'Oison et le Rat",
        "Le Lion et le Léopard",
        "Le Lièvre, ses amis et les deux chevreuils",
        "Le Paon, les deux Oisons et le Plongeon",
        "Le Parricide",
        "Le Perroquet confiant",
        "Le Renard déguisé",
        "Le Renard qui prêche",
        "Le Rhinocéros et le Dromadaire",
        "Le Roi Alphonse",
        "Le Rossignol et le Paon",
        "Le Sanglier et les Rossignols",
        "Les Deux Bacheliers",
        "Les Enfants et les Perdreaux",
        "Les Singes et le Léopard",
        "L'Aigle et la Colombe",
        "L'Amour et sa mère",
        "L'Hermine, le Castor et le Sanglier",
        "L'Inondation",
    ],
    "Livre IV": [
        "Don Quichotte",
        "La Fauvette et le Rossignol",
        "La Guenon, le Singe et la Noix",
        "La Vipère et la Sangsue",
        "Le Chat et les Rats",
        "Le Coq fanfaron",
        "Le Courtisan et le Dieu Protée",
        "Le Hibou et le Pigeon",
        "Le Laboureur de Castille",
        "Le Lapin et la Sarcelle",
        "Le Miroir de la vérité",
        "Le Pacha et le Dervis",
        "Le Perroquet",
        "Le Philosophe et le Chat-huant",
        "Le Savant et le Fermier",
        "Le Voyage",
        "Les Deux Chauves",
        "Les Deux Paysans et le Nuage",
        "L'Avare et son Fils",
        "L'Habit d'Arlequin",
        "L'Écureuil, le Chien et le Renard",
        "Pan et la Fortune",
    ],
    "Livre V": [
        "Jupiter et Minos",
        "La Chenille",
        "La Colombe et son nourrisson",
        "La Guêpe et l'Abeille",
        "La Sauterelle",
        "La Tourterelle et la Fauvette",
        "Le Berger et le Rossignol",
        "Le Charlatan",
        "Le Chien coupable",
        "Le Crocodile et l'Esturgeon",
        "Le Hérisson et les Lapins",
        "Le Léopard et l'Écureuil",
        "Le Milan et le Pigeon",
        "Le Paysan et la Rivière",
        "Le Petit Chien",
        "Le Poisson volant",
        "Le Procès des deux Renards",
        "Le Prêtre de Jupiter",
        "Les Deux Lions",
        "L'Aigle et le Hibou",
        "L'Auteur et les Souris",
        "L'Âne et la Flûte",
        "Ruth",
        "Tobie",
        "Épilogue",
    ],
}


# ---------------------------------------------------------------------------
# Houdar de La Motte — Fables (1719), ~100 fables on a single page
# ---------------------------------------------------------------------------

LAMOTTE_PAGE = "Fables_(Houdar_de_La_Motte)"

# Sections to skip (dedications, prologues, not fables)
LAMOTTE_SKIP = {
    "PROLOGUE",
    "A MR LE DUC DE NOAILLES",
}

# ---------------------------------------------------------------------------
# Augusta Coupey — Fables originales (1881), 100 fables across 5 books
# Pages follow pattern: Fables_originales/Livre_{X}/Fable_{NN}
# ---------------------------------------------------------------------------

COUPEY_EDITION = "Fables_originales"

COUPEY_FABLES = {
    "Livre I": 18,
    "Livre II": 18,
    "Livre III": 20,
    "Livre IV": 21,
    "Livre V": 23,
}


# ---------------------------------------------------------------------------
# Pierre Lachambeaudie — Fables et Poésies (1854) + Fables nouvelles (1865)
# Individual pages per fable, fetched dynamically from TOC pages.
# ---------------------------------------------------------------------------

LACHAMBEAUDIE_TOC_PAGES = [
    "Œuvres_de_P._Lachambeaudie._―_Fables_et_Poésies_(1854)",
    "Fables_et_Poésies_nouvelles_(Lachambeaudie_1865)",
]

# Patterns to identify fable page links (vs poésies, préfaces, etc.)
LACHAMBEAUDIE_SUFFIXES = ["(Lachambeaudie 1854)", "(Lachambeaudie 1865)"]

# Pages to skip (not fables — poems, letters, prefaces)
LACHAMBEAUDIE_SKIP_KEYWORDS = {
    "Lettre de", "Le poëte", "Préface", "Table", "Épilogue",
    "Ah ! qu", "Alain Chartier", "Anacréon",
    "Béranger", "Chanson ", "Complainte", "Couplet",
    "Hymne ", "Invocation", "Ode ", "Prière", "Sonnet",
    "Toast", "À mon", "À ma", "Aux ",
    "Sur un Tableau",
}


# ---------------------------------------------------------------------------
# Jean-Pons-Guillaume Viennet — Les Fables complètes (1865)
# Individual pages with suffix "(Viennet)", discovered via search API.
# ---------------------------------------------------------------------------

VIENNET_SUFFIX = "(Viennet)"
VIENNET_AUTHOR = "Viennet"

# ---------------------------------------------------------------------------
# Antoine le Bailly — Les Fables (1811)
# Individual pages with suffix "(Le Bailly)", discovered via search API.
# ---------------------------------------------------------------------------

LEBAILLY_SUFFIX = "(Le Bailly)"
LEBAILLY_AUTHOR = "Le Bailly"


# ---------------------------------------------------------------------------
# Download utilities
# ---------------------------------------------------------------------------

def fetch_wikisource_page(page_title: str) -> str | None:
    """Fetch rendered text of a Wikisource page via the parse API.

    Returns the raw text (HTML stripped) or None on failure.
    """
    params = {
        "action": "parse",
        "page": page_title,
        "prop": "text",
        "disableeditsection": "1",
        "disabletoc": "1",
        "format": "json",
    }

    url = f"{BASE_URL}?{urllib.parse.urlencode(params)}"
    max_retries = 5
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PetitFabuliste/1.0 (educational project)"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            if "error" in data:
                print(f"    WARNING: API error for '{page_title}': {data['error'].get('info', '')}")
                return None

            html_content = data["parse"]["text"]["*"]

            # Convert HTML to text
            text = re.sub(r'<br\s*/?>', '\n', html_content)
            text = re.sub(r'</p>', '\n', text)
            text = re.sub(r'<style[^>]*>.*?</style>', '', text, flags=re.DOTALL)
            text = re.sub(r'<script[^>]*>.*?</script>', '', text, flags=re.DOTALL)
            text = re.sub(r'<[^>]+>', '', text)
            text = htmlmod.unescape(text)

            return text
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < max_retries - 1:
                wait = 5 * (2 ** attempt)
                print(f"    Rate limited, waiting {wait}s (attempt {attempt+1}/{max_retries})...")
                time.sleep(wait)
            else:
                print(f"    ERROR fetching '{page_title}': {e}")
                return None
        except Exception as e:
            print(f"    ERROR fetching '{page_title}': {e}")
            return None
    return None


def clean_text(raw: str, title: str) -> str:
    """Clean fetched text into clean verse/prose content."""
    lines = [l.strip() for l in raw.split("\n")]
    lines = [l for l in lines if l]

    # Find the title line in uppercase and take everything after it
    title_upper = title.upper()
    start_idx = None
    for i, line in enumerate(lines):
        if title_upper in line.upper() and len(line) < len(title) + 20:
            start_idx = i + 1
            break

    if start_idx is None:
        # Fallback: skip header lines (navigation, metadata)
        start_idx = 0
        for i, line in enumerate(lines):
            if line.startswith("◄") or "Bernardin" in line or "Delloye" in line:
                start_idx = i + 1
            if re.match(r'^[A-ZÀ-Ü\s,\'\u2019-]+$', line) and len(line) > 5:
                start_idx = i + 1
                break

    fable_lines = lines[start_idx:]

    # Remove trailing footnotes
    cleaned = []
    for line in fable_lines:
        if line.startswith("↑"):
            break
        line = re.sub(r'\[\d+\]', '', line).strip()
        if line:
            cleaned.append(line)

    text = "\n".join(cleaned)
    text = text.replace("\ufeff", "").replace("\u200c", "").replace("\u200b", "")
    return text.strip()


# ---------------------------------------------------------------------------
# Author-specific page title builders
# ---------------------------------------------------------------------------

def build_lafontaine_page_title(title: str, book: str) -> str:
    """Build the Wikisource page title for a La Fontaine fable."""
    slug = LAFONTAINE_SLUG_OVERRIDES.get(title)
    if slug is None:
        slug = title.replace(" ", "_")
    if book == "Livre XII" and title in LAFONTAINE_SLUG_OVERRIDES:
        slug = LAFONTAINE_SLUG_OVERRIDES[title]
    # Wikisource uses typographic apostrophes in URLs
    slug = slug.replace("'", "\u2019")
    return f"{LAFONTAINE_EDITION}/{slug}"


def build_florian_page_title(title: str, book: str) -> str:
    """Build the Wikisource page title for a Florian fable."""
    book_num = book.split()[-1]
    roman_to_int = {"I": "1", "II": "2", "III": "3", "IV": "4", "V": "5"}
    book_num = roman_to_int.get(book_num, book_num)
    slug = title.replace(" ", "_")
    slug = slug.replace("'", "\u2019")
    return f"{FLORIAN_EDITION}/{book_num}/{slug}"


def build_coupey_page_title(title: str, book: str) -> str:
    """Build the Wikisource page title for a Coupey fable.

    Title is the fable number (e.g. "01", "02").
    """
    return f"{COUPEY_EDITION}/{book.replace(' ', '_')}/Fable_{title}"


# ---------------------------------------------------------------------------
# Coupey-specific text cleaning
# ---------------------------------------------------------------------------

def clean_coupey_text(raw: str) -> tuple[str, str]:
    """Extract title and cleaned text from a Coupey fable page.

    Returns (title, text) tuple.
    """
    lines = [l.strip() for l in raw.split("\n")]
    lines = [l for l in lines if l]

    # Find the "FABLE X." line
    fable_start = None
    for i, line in enumerate(lines):
        if re.match(r'^FABLE\s+[IVXLC]+\.?$', line):
            fable_start = i
            break

    if fable_start is None:
        # Fallback: look for first line that looks like a title after metadata
        fable_start = 0
        for i, line in enumerate(lines):
            if line.startswith("◄"):
                fable_start = i + 1
                break

    # The next non-empty line after "FABLE X." should be the title
    title = ""
    content_start = fable_start + 1
    for i in range(fable_start + 1, min(fable_start + 5, len(lines))):
        if lines[i] and not lines[i].startswith("FABLE"):
            title = lines[i]
            content_start = i + 1
            break

    # Extract content
    fable_lines = lines[content_start:]

    # Remove trailing footnotes and navigation
    cleaned = []
    for line in fable_lines:
        if line.startswith("↑") or line.startswith("◄"):
            break
        line = re.sub(r'\[\d+\]', '', line).strip()
        if line:
            cleaned.append(line)

    text = "\n".join(cleaned)
    text = text.replace("\ufeff", "").replace("\u200c", "").replace("\u200b", "")
    return title.strip(), text.strip()


# ---------------------------------------------------------------------------
# Houdar de La Motte single-page download
# ---------------------------------------------------------------------------

def download_lamotte(existing: set, out_file) -> int:
    """Download all La Motte fables from the single combined page.

    Splits the page by uppercase title markers and writes each fable.
    Returns the number of newly downloaded fables.
    """
    author = "Houdar de La Motte"

    print(f"\n  Fetching single page: {LAMOTTE_PAGE}")
    raw = fetch_wikisource_page(LAMOTTE_PAGE)
    if raw is None:
        print("  ERROR: Could not fetch La Motte page")
        return 0

    print(f"  Page size: {len(raw)} chars")

    lines = raw.split("\n")

    # Find all title-like lines (all uppercase, short, alphabetic content)
    title_positions = []
    for i, line in enumerate(lines):
        line_s = line.strip()
        if (len(line_s) > 3 and len(line_s) < 80
                and line_s == line_s.upper()
                and any(c.isalpha() for c in line_s)
                and not line_s.startswith("(")
                and not line_s.startswith("[")
                and not line_s.startswith("À ")  # dedication lines
                ):
            title_positions.append((i, line_s))

    # Merge consecutive title lines (multi-line titles like "L'ENFANT" + "ET LES NOIS.")
    merged_titles = []
    i = 0
    while i < len(title_positions):
        idx, title = title_positions[i]
        # Check if next title line is immediately adjacent (within 3 lines)
        if i + 1 < len(title_positions):
            next_idx, next_title = title_positions[i + 1]
            if next_idx - idx <= 4 and len(title) < 20:
                # Likely a continuation
                title = title + " " + next_title
                idx = title_positions[i + 1][0]
                i += 2
                merged_titles.append((title_positions[i - 2][0], idx, title))
                continue
        merged_titles.append((idx, idx, title))
        i += 1

    # Extract fables between title boundaries
    new_count = 0
    skipped = 0
    errors = 0

    for section_idx in range(len(merged_titles)):
        start_line_idx, title_end_idx, title_raw = merged_titles[section_idx]

        # Skip non-fable sections
        if title_raw in LAMOTTE_SKIP:
            continue

        # Determine end of this fable (start of next title, or end of file)
        if section_idx + 1 < len(merged_titles):
            end_line_idx = merged_titles[section_idx + 1][0]
        else:
            end_line_idx = len(lines)

        # Clean title: capitalize properly
        title_clean = title_raw.strip().rstrip(".")
        # Title case but preserve common French words
        title_clean = title_clean.title()
        # Fix common contractions
        title_clean = re.sub(r"\bL\s*'", "L'", title_clean)
        title_clean = re.sub(r"\bD\s*'", "D'", title_clean)

        key = f"{author}::{title_clean}::"
        if key in existing:
            skipped += 1
            continue

        # Extract text between title and next title
        section_lines = lines[title_end_idx + 1:end_line_idx]
        cleaned = []
        for line in section_lines:
            line_s = line.strip()
            if not line_s:
                continue
            # Skip footnote markers
            if line_s.startswith("(") and line_s.endswith(")") and len(line_s) > 50:
                continue
            line_s = re.sub(r'\[\d+\]', '', line_s).strip()
            if line_s:
                cleaned.append(line_s)

        text = "\n".join(cleaned)
        text = text.replace("\ufeff", "").replace("\u200c", "").replace("\u200b", "")
        text = text.strip()

        if not text or len(text) < 20:
            errors += 1
            continue

        entry = {
            "auteur": author,
            "titre": title_clean,
            "livre": "",
            "texte": text,
        }
        out_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
        out_file.flush()
        existing.add(key)
        new_count += 1
        print(f"    ✓ {title_clean} ({len(text)} chars)")

    print(f"\n  Summary: {new_count} new, {skipped} skipped, {errors} errors")
    return new_count


# ---------------------------------------------------------------------------
# Lachambeaudie — dynamic discovery from TOC pages
# ---------------------------------------------------------------------------

def fetch_page_links(page_title: str) -> list[str]:
    """Fetch all internal links from a Wikisource page via the parse API."""
    params = {
        "action": "parse",
        "page": page_title,
        "prop": "links",
        "format": "json",
    }
    url = f"{BASE_URL}?{urllib.parse.urlencode(params)}"
    max_retries = 5
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PetitFabuliste/1.0 (educational project)"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if "error" in data:
                return []
            links = data["parse"]["links"]
            # Only namespace 0 (main) pages
            return [l["*"] for l in links if l.get("ns", -1) == 0 and l.get("exists", "") == ""]
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < max_retries - 1:
                wait = 5 * (2 ** attempt)
                print(f"    Rate limited, waiting {wait}s (attempt {attempt+1}/{max_retries})...")
                time.sleep(wait)
            else:
                print(f"  ERROR fetching links from '{page_title}': {e}")
                return []
        except Exception as e:
            print(f"  ERROR fetching links from '{page_title}': {e}")
            return []
    return []


def is_lachambeaudie_fable(title: str) -> bool:
    """Check if a Lachambeaudie page title is likely a fable (not a poem)."""
    # Must end with one of our known suffixes
    if not any(title.endswith(s) for s in LACHAMBEAUDIE_SUFFIXES):
        return False
    # Skip non-fable content
    for keyword in LACHAMBEAUDIE_SKIP_KEYWORDS:
        if keyword in title:
            return False
    return True


def clean_lachambeaudie_title(page_title: str) -> str:
    """Extract clean fable title from a Lachambeaudie page title.

    E.g. "L'Abeille_et_l'araignée_(Lachambeaudie_1854)" -> "L'Abeille et l'araignée"
    """
    # Remove suffix
    for suffix in LACHAMBEAUDIE_SUFFIXES:
        if page_title.endswith(suffix):
            title = page_title[: -len(suffix)].rstrip("_").rstrip()
            break
    else:
        title = page_title
    # Underscores to spaces
    title = title.replace("_", " ")
    # Normalize apostrophes
    title = title.replace("\u2019", "'")
    return title.strip()


def download_lachambeaudie(existing: set, out_file) -> int:
    """Download Lachambeaudie fables by discovering pages from TOC.

    Returns the number of newly downloaded fables.
    """
    author = "Lachambeaudie"
    new_count = 0
    skipped = 0
    errors = 0

    # Discover all fable pages from TOC pages
    all_fable_pages = []
    for toc_page in LACHAMBEAUDIE_TOC_PAGES:
        print(f"\n  Fetching TOC: {toc_page}")
        links = fetch_page_links(toc_page)
        fable_links = [l for l in links if is_lachambeaudie_fable(l)]
        print(f"    Found {len(fable_links)} fable pages")
        all_fable_pages.extend(fable_links)

    # Deduplicate while preserving order
    seen = set()
    fable_pages = []
    for p in all_fable_pages:
        if p not in seen:
            seen.add(p)
            fable_pages.append(p)

    print(f"\n  Total unique fable pages: {len(fable_pages)}")

    for page_title in fable_pages:
        title = clean_lachambeaudie_title(page_title)
        key = f"{author}::{title}::"
        if key in existing:
            skipped += 1
            continue

        raw = fetch_wikisource_page(page_title)
        if raw is None:
            errors += 1
            continue

        # Clean: remove title line and trailing footnotes
        lines = [l.strip() for l in raw.split("\n")]
        lines = [l for l in lines if l]

        # Skip header (navigation, page numbers, title repetition)
        start_idx = 0
        title_upper = title.upper()
        for i, line in enumerate(lines):
            if title_upper in line.upper() or line.startswith("◄"):
                start_idx = i + 1
        # Also skip blank numbers/navigation at start
        while start_idx < len(lines) and re.match(r'^\d+$', lines[start_idx]):
            start_idx += 1

        fable_lines = lines[start_idx:]
        cleaned = []
        for line in fable_lines:
            if line.startswith("↑") or line.startswith("◄"):
                break
            if re.match(r'^\d+$', line):  # standalone page numbers
                continue
            line = re.sub(r'\[\d+\]', '', line).strip()
            if line:
                cleaned.append(line)

        text = "\n".join(cleaned)
        text = text.replace("\ufeff", "").replace("\u200c", "").replace("\u200b", "")
        text = text.strip()

        if not text or len(text) < 20:
            print(f"    WARNING: '{title}' too short ({len(text)} chars)")
            errors += 1
            continue

        entry = {
            "auteur": author,
            "titre": title,
            "livre": "",
            "texte": text,
        }
        out_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
        out_file.flush()
        existing.add(key)
        new_count += 1
        print(f"    ✓ {title} ({len(text)} chars)")

        # Rate limit
        time.sleep(5)

    print(f"\n  Summary: {new_count} new, {skipped} skipped, {errors} errors (of {len(fable_pages)} total)")
    return new_count


# ---------------------------------------------------------------------------
# Generic suffix-based authors (Viennet, Le Bailly)
# Pages are titled "Titre de la fable (Auteur)" and discovered via search.
# ---------------------------------------------------------------------------

def search_pages_by_suffix(suffix: str) -> list[str]:
    """Discover all Wikisource page titles ending with a given suffix.

    Uses the MediaWiki search API with continuation to find all pages.
    """
    all_pages = []
    params = {
        "action": "query",
        "list": "search",
        "srsearch": f"intitle:\"{suffix}\"",
        "srlimit": "50",
        "srnamespace": "0",
        "format": "json",
    }

    max_retries = 5
    offset = 0

    while True:
        if offset:
            params["sroffset"] = str(offset)
        url = f"{BASE_URL}?{urllib.parse.urlencode(params)}"

        fetched = False
        for attempt in range(max_retries):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "PetitFabuliste/1.0 (educational project)"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                fetched = True
                break
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < max_retries - 1:
                    wait = 5 * (2 ** attempt)
                    print(f"    Rate limited, waiting {wait}s (attempt {attempt+1}/{max_retries})...")
                    time.sleep(wait)
                else:
                    print(f"  ERROR searching for '{suffix}': {e}")
                    return all_pages
            except Exception as e:
                print(f"  ERROR searching for '{suffix}': {e}")
                return all_pages

        if not fetched:
            break

        results = data.get("query", {}).get("search", [])
        for r in results:
            title = r["title"]
            if title.endswith(suffix):
                all_pages.append(title)

        # Continue pagination
        if "continue" in data:
            offset = data["continue"]["sroffset"]
            time.sleep(2)
        else:
            break

    return sorted(set(all_pages))


def clean_title_from_suffix(page_title: str, suffix: str) -> str:
    """Extract clean fable title from a suffix-based page title.

    E.g. "La Guêpe et la Grenouille (Viennet)" -> "La Guêpe et la Grenouille"
    """
    title = page_title[: -len(suffix)].rstrip()
    title = title.replace("\u2019", "'")
    return title.strip()


def download_suffix_author(author_name: str, suffix: str, existing: set, out_file) -> int:
    """Download fables for an author whose pages use a suffix pattern.

    Discovers pages via search API, downloads and cleans each one.
    Returns the number of newly downloaded fables.
    """
    new_count = 0
    skipped = 0
    errors = 0

    print(f"\n  Discovering pages with suffix '{suffix}'...")
    fable_pages = search_pages_by_suffix(suffix)
    print(f"  Found {len(fable_pages)} fable pages")

    for page_title in fable_pages:
        title = clean_title_from_suffix(page_title, suffix)
        key = f"{author_name}::{title}::"
        if key in existing:
            skipped += 1
            continue

        raw = fetch_wikisource_page(page_title)
        if raw is None:
            errors += 1
            continue

        # Clean: the standard pattern is header line + title line + text
        lines = [l.strip() for l in raw.split("\n")]
        lines = [l for l in lines if l]

        # Find title line (usually line after header metadata)
        title_upper = title.upper()
        start_idx = 0
        for i, line in enumerate(lines):
            line_clean = line.rstrip(".")
            if title_upper in line_clean.upper() and len(line) < len(title) + 30:
                start_idx = i + 1
                break

        if start_idx == 0:
            # Fallback: skip the first line (always metadata header)
            start_idx = 1
            # Check if line 1 looks like a title
            if len(lines) > 1 and len(lines[1]) < 80:
                start_idx = 2

        fable_lines = lines[start_idx:]
        cleaned = []
        for line in fable_lines:
            if line.startswith("↑") or line.startswith("◄"):
                break
            if re.match(r'^\d+$', line):  # standalone page numbers
                continue
            line = re.sub(r'\[\d+\]', '', line).strip()
            if line:
                cleaned.append(line)

        text = "\n".join(cleaned)
        text = text.replace("\ufeff", "").replace("\u200c", "").replace("\u200b", "")
        text = text.strip()

        if not text or len(text) < 20:
            print(f"    WARNING: '{title}' too short ({len(text)} chars)")
            errors += 1
            continue

        entry = {
            "auteur": author_name,
            "titre": title,
            "livre": "",
            "texte": text,
        }
        out_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
        out_file.flush()
        existing.add(key)
        new_count += 1
        print(f"    ✓ {title} ({len(text)} chars)")

        # Rate limit
        time.sleep(5)

    print(f"\n  Summary: {new_count} new, {skipped} skipped, {errors} errors (of {len(fable_pages)} total)")
    return new_count


# ---------------------------------------------------------------------------
# Download logic
# ---------------------------------------------------------------------------

def download_author(author: str, fables_dict: dict, build_page_fn, existing: set, out_file) -> int:
    """Download all fables for one author, skipping already-downloaded ones.

    Writes each fable to out_file immediately after download.
    Returns the number of newly downloaded fables.
    """
    new_count = 0
    skipped = 0
    errors = 0

    for book, fable_titles in fables_dict.items():
        print(f"\n  {book} ({len(fable_titles)} fables)")
        for title in fable_titles:
            key = f"{author}::{title}::{book}"
            if key in existing:
                skipped += 1
                continue

            page_title = build_page_fn(title, book)
            raw = fetch_wikisource_page(page_title)
            if raw is None:
                errors += 1
                continue

            text = clean_text(raw, title)
            if not text or len(text) < 20:
                print(f"    WARNING: '{title}' too short ({len(text)} chars)")
                errors += 1
                continue

            entry = {
                "auteur": author,
                "titre": title,
                "livre": book,
                "texte": text,
            }
            out_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            out_file.flush()
            existing.add(key)
            new_count += 1
            print(f"    ✓ {title} ({len(text)} chars)")

            # Rate limit — Wikisource is strict
            time.sleep(5)

    total = sum(len(f) for f in fables_dict.values())
    print(f"\n  Summary: {new_count} new, {skipped} skipped, {errors} errors (of {total} total)")
    return new_count


def download_coupey(existing: set, out_file) -> int:
    """Download all Coupey fables, extracting titles from pages.

    Returns the number of newly downloaded fables.
    """
    author = "Coupey"
    new_count = 0
    skipped = 0
    errors = 0

    for book, num_fables in COUPEY_FABLES.items():
        print(f"\n  {book} ({num_fables} fables)")
        for fable_num in range(1, num_fables + 1):
            num_str = f"{fable_num:02d}"
            page_title = build_coupey_page_title(num_str, book)

            # Check if we already have this page (by page key)
            page_key = f"{author}::{page_title}::{book}"
            if page_key in existing:
                skipped += 1
                continue

            raw = fetch_wikisource_page(page_title)
            if raw is None:
                errors += 1
                continue

            title, text = clean_coupey_text(raw)
            if not title:
                title = f"Fable {num_str}"
            if not text or len(text) < 20:
                print(f"    WARNING: '{title}' too short ({len(text)} chars)")
                errors += 1
                continue

            # Also check by actual title
            title_key = f"{author}::{title}::{book}"
            if title_key in existing:
                skipped += 1
                continue

            entry = {
                "auteur": author,
                "titre": title,
                "livre": book,
                "texte": text,
            }
            out_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            out_file.flush()
            existing.add(page_key)
            existing.add(title_key)
            new_count += 1
            print(f"    ✓ {title} ({len(text)} chars)")

            # Rate limit
            time.sleep(5)

    total = sum(COUPEY_FABLES.values())
    print(f"\n  Summary: {new_count} new, {skipped} skipped, {errors} errors (of {total} total)")
    return new_count


def load_existing(output_path: Path) -> set[str]:
    """Load already-downloaded fable keys from the JSONL file."""
    existing = set()
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                key = f"{entry['auteur']}::{entry['titre']}::{entry.get('livre', '')}"
                existing.add(key)
    return existing


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Download fables from Wikisource")
    parser.add_argument("--author", default="all",
                        choices=["lafontaine", "florian", "lamotte", "coupey",
                                 "lachambeaudie", "viennet", "lebailly", "all"],
                        help="Which author(s) to download (default: all)")
    args = parser.parse_args()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing = load_existing(OUTPUT_PATH)
    print(f"Output: {OUTPUT_PATH} ({len(existing)} fables already downloaded)")

    authors_to_download = []
    if args.author in ("lafontaine", "all"):
        authors_to_download.append(("La Fontaine", LAFONTAINE_FABLES, build_lafontaine_page_title))
    if args.author in ("florian", "all"):
        authors_to_download.append(("Florian", FLORIAN_FABLES, build_florian_page_title))

    with open(OUTPUT_PATH, "a", encoding="utf-8") as f:
        for author_name, fables_dict, build_fn in authors_to_download:
            total = sum(len(v) for v in fables_dict.values())
            print(f"\n{'='*60}")
            print(f"{author_name} ({total} fables)")
            print(f"{'='*60}")
            download_author(author_name, fables_dict, build_fn, existing, f)

        if args.author in ("lamotte", "all"):
            print(f"\n{'='*60}")
            print(f"Houdar de La Motte (single page)")
            print(f"{'='*60}")
            download_lamotte(existing, f)

        if args.author in ("coupey", "all"):
            total = sum(COUPEY_FABLES.values())
            print(f"\n{'='*60}")
            print(f"Coupey ({total} fables)")
            print(f"{'='*60}")
            download_coupey(existing, f)

        if args.author in ("lachambeaudie", "all"):
            print(f"\n{'='*60}")
            print(f"Lachambeaudie (dynamic discovery from TOC)")
            print(f"{'='*60}")
            download_lachambeaudie(existing, f)

        if args.author in ("viennet", "all"):
            print(f"\n{'='*60}")
            print(f"{VIENNET_AUTHOR} (search-based discovery)")
            print(f"{'='*60}")
            download_suffix_author(VIENNET_AUTHOR, VIENNET_SUFFIX, existing, f)

        if args.author in ("lebailly", "all"):
            print(f"\n{'='*60}")
            print(f"{LEBAILLY_AUTHOR} (search-based discovery)")
            print(f"{'='*60}")
            download_suffix_author(LEBAILLY_AUTHOR, LEBAILLY_SUFFIX, existing, f)

    total_now = len(existing)
    print(f"\n{'='*60}")
    print(f"Done! {total_now} fables total in {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
