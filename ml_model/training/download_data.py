"""
ÉTAPE 1 - Conception des mots à dessiner
Script de téléchargement automatique des données Quick Draw depuis Google

Ce script organise les mots à dessiner par catégories et télécharge automatiquement
les ensembles de données depuis le Quick Draw Dataset de Google.
"""

import os
import requests
from tqdm import tqdm
import numpy as np
import random
from pathlib import Path

BASE_URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/"

# Organisation des mots par thèmes pour faciliter la sélection pendant le jeu
# 30 catégories Quick Draw "beginner-friendly", choisies pour limiter les ambiguïtés visuelles
WORDS_BY_CATEGORY = {
    "transport_et_mobilite": [
        "airplane", "bicycle"
    ],
    "objets_du_quotidien": [
        "backpack", "book", "key", "umbrella"
    ],
    "nourriture_et_formes": [
        "apple", "banana", "hamburger", "pizza"
    ],
    "symboles": [
        "bowtie", "crown", "diamond", "rainbow"
    ],
    "maison_et_mobilier": [
        "chair", "door", "ladder", "clock"
    ],
    "objets_simples": [
        "broom", "camera", "eyeglasses", "light bulb"
    ],
    "nature": [
        "flower", "mountain", "cactus"
    ],
    "animaux": [
        "fish", "snake"
    ],
    "structures_et_accessoires": [
        "castle", "scissors", "guitar"
    ]
}


# Liste plate de toutes les catégories pour le téléchargement
ALL_CATEGORIES = []
for words in WORDS_BY_CATEGORY.values():
    ALL_CATEGORIES.extend(words)


# ============================================================================
# Fonctions utilitaires pour la sélection de mots
# ============================================================================

def get_words_by_category(category_name):
    """
    Récupère tous les mots d'une catégorie spécifique.

    Args:
        category_name (str): Le nom de la catégorie

    Returns:
        list: Liste des mots de la catégorie
    """
    return WORDS_BY_CATEGORY.get(category_name, [])


def get_random_words(n=10, category=None):
    """
    Sélectionne n mots aléatoires, optionnellement d'une catégorie spécifique.

    Args:
        n (int): Nombre de mots à sélectionner
        category (str, optional): Catégorie spécifique ou None pour toutes

    Returns:
        list: Liste de n mots aléatoires
    """
    if category and category in WORDS_BY_CATEGORY:
        words = WORDS_BY_CATEGORY[category]
    else:
        words = ALL_CATEGORIES

    return random.sample(words, min(n, len(words)))


def get_available_categories():
    """
    Retourne la liste de toutes les catégories disponibles.

    Returns:
        list: Liste des noms de catégories
    """
    return list(WORDS_BY_CATEGORY.keys())


def print_categories_info():
    """
    Affiche des informations sur les catégories et les mots disponibles.
    """
    print("\n" + "="*70)
    print("ÉTAPE 1 - Mots à dessiner organisés par catégories")
    print("="*70)

    total_words = 0
    for category, words in WORDS_BY_CATEGORY.items():
        print(f"\n{category.upper()}: {len(words)} mots")
        print(f"  Exemples: {', '.join(words[:5])}")
        total_words += len(words)

    print(f"\n{'='*70}")
    print(f"TOTAL: {len(WORDS_BY_CATEGORY)} catégories, {total_words} mots")
    print("="*70 + "\n")


# ============================================================================
# Téléchargement automatique des données depuis Quick Draw Dataset
# ============================================================================

def download_category(category, output_dir):
    """
    Télécharge les données d'une catégorie depuis Quick Draw Dataset.

    Args:
        category (str): Nom de la catégorie à télécharger
        output_dir (str): Répertoire de destination
    """
    url = BASE_URL + category.replace(" ", "%20") + ".npy"
    filename = os.path.join(output_dir, f"{category.replace(' ', '_')}.npy")

    if os.path.exists(filename):
        print(f"Skipping {category}, already downloaded")
        return

    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()

        total_size = int(response.headers.get('content-length', 0))

        with open(filename, 'wb') as f, tqdm(
            desc=category,
            total=total_size,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
        ) as pbar:
            for data in response.iter_content(chunk_size=1024):
                size = f.write(data)
                pbar.update(size)

        print(f"Downloaded {category}")
    except Exception as e:
        print(f"Error downloading {category}: {e}")


def save_categories_file(output_dir):
    """
    Sauvegarde la liste des catégories dans un seul fichier.

    Args:
        output_dir (str): Répertoire de destination
    """
    # Source de vérité unique pour les catégories utilisées
    categories_file = os.path.join(output_dir, "categories.txt")
    with open(categories_file, 'w', encoding='utf-8') as f:
        for category in ALL_CATEGORIES:
            f.write(category + '\n')

    print(f"\nCategories saved to:")
    print(f"  - {categories_file}")


def main():
    """
    Fonction principale pour télécharger toutes les catégories.
    """
    script_dir = Path(__file__).resolve().parent
    output_dir = script_dir.parent / "data"
    os.makedirs(str(output_dir), exist_ok=True)

    # Afficher les informations sur les catégories
    print_categories_info()

    print(f"\nDownloading {len(ALL_CATEGORIES)} categories from Quick Draw dataset...")
    print("Note: Each file is ~20-100MB. Total download size may be large.")
    print("You can interrupt with Ctrl+C and resume later\n")

    # Télécharger chaque catégorie
    for i, category in enumerate(ALL_CATEGORIES, 1):
        print(f"\n[{i}/{len(ALL_CATEGORIES)}] Downloading {category}...")
        download_category(category, output_dir)

    # Sauvegarder la liste des catégories
    save_categories_file(output_dir)

    print("\n" + "="*70)
    print("Download complete!")
    print(f"Files saved to: {output_dir}")
    print("="*70)


if __name__ == "__main__":
    main()
