# Projet Pictionary ML - Dossier Architecture

## 1. Contexte et objectif
Ce projet est une application web de type "Pictionary" : un utilisateur dessine un mot, et un modele de machine learning tente de le reconnaitre en temps reel.

L'objectif pedagogique est de montrer une chaine complete :
- frontend interactif (React + canvas),
- API backend (FastAPI),
- persistance (PostgreSQL),
- inference d'un modele de vision (PyTorch),
- orchestration locale ou Docker.

## 2. Perimetre fonctionnel livre
Le livrable actuel couvre :
- creation de compte et connexion,
- mode invite (sans persistance),
- session de jeu en sprint de 10 manches,
- 15 secondes par manche,
- predictions top-5 en temps reel,
- score par manche + score global,
- historique des manches (BDD),
- classement joueurs (leaderboard),
- affichage des categories exposees par le modele charge.

## 3. Architecture globale

```text
Frontend React (port 3000)
        |
        | HTTP/JSON (REST)
        v
Backend FastAPI (port 8000)
        |
        +--> PostgreSQL (users, games)
        |
        +--> Modele PyTorch (inference CPU)
```

### 3.1 Frontend
Responsabilites principales :
- gestion de l'authentification (inscription/connexion),
- capture du dessin via canvas HTML5,
- envoi periodique des images a `/api/predict`,
- orchestration du sprint (timer, rounds, score),
- affichage des predictions, statistiques et leaderboard.

Composants cles :
- `frontend/src/App.js`
- `frontend/src/components/Game.js`
- `frontend/src/components/Canvas.js`
- `frontend/src/components/UserProfile.js`
- `frontend/src/services/api.js`

### 3.2 Backend
Responsabilites principales :
- exposition des endpoints REST,
- validation des payloads (Pydantic),
- lecture/ecriture BDD via SQLAlchemy,
- chargement du modele et inference,
- exposition dynamique des categories du modele.

Modules cles :
- `backend/main.py`
- `backend/api/users.py`
- `backend/api/games.py`
- `backend/api/predictions.py`
- `backend/utils/ml_predictor.py`
- `backend/models/*.py`

### 3.3 Base de donnees
Deux tables principales :
- `users` : informations compte + statistiques cumulees,
- `games` : traces des manches (mot, resultat, score, predictions, drawing_data).

La creation des tables est effectuee au demarrage backend (`Base.metadata.create_all`).

### 3.4 Brique ML
- framework : PyTorch,
- checkpoint principal attendu : `ml_model/saved_models/drawing_classifier_30.pth`,
- categories : `ml_model/data/categories.txt` (ou fallback `saved_models/categories.txt`),
- pretraitement inferentiel coherent avec l'entrainement (grayscale, inversion, crop, padding carre, resize 64x64).

## 4. Flux de fonctionnement

### 4.1 Flux "partie"
1. Le frontend recupere les categories (`GET /api/categories`).
2. Il construit un ordre aleatoire de 10 mots.
3. Pour chaque manche, il cree un enregistrement (`POST /api/games/`).
4. A chaque trait, le canvas envoie une image base64 (`POST /api/predict`).
5. Si le mot cible est detecte avec confiance > 0.35, la manche est validee.
6. A la fin de manche (succes/timeout/skip), le frontend met a jour le game (`PUT /api/games/{id}`).
7. A la derniere manche, la session est consolidee dans les stats utilisateur.

### 4.2 Flux "profil"
1. Recuperation profil (`GET /api/users/{id}`).
2. Recuperation classement (`GET /api/users/?limit=10`).
3. Affichage score total, parties, meilleur temps, moyenne.

## 5. Choix d'architecture et justification
- **FastAPI** : rapidite de developpement, docs Swagger automatiques, validation robuste.
- **React + canvas** : adaptation naturelle au dessin temps reel.
- **PostgreSQL** : relationnel simple pour users/games, bonne robustesse.
- **PyTorch** : controle du pipeline d'entrainement/inference et checkpointing simple.
- **Separation frontend/backend/ml_model** : lisibilite, evolutivite et testabilite.

## 6. Arborescence utile (lecture evaluateur)

```text
ProjetBigData/
├── backend/        # API + BDD + inference
├── frontend/       # interface de jeu
├── ml_model/       # data, training, modeles sauvegardes
├── scripts/        # scripts d'installation/lancement
└── docs/           # dossier documentaire consolide (4 fichiers)
```

## 7. Hypotheses et limites du design actuel
- inference effectuee sur CPU (pas d'acceleration GPU cote backend),
- absence d'authentification par token (login simple),
- tables creees au runtime (pas de migration Alembic),
- robustesse de la prediction sensible a la qualite du trace utilisateur.
