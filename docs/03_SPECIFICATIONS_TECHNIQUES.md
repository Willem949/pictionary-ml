# Projet Pictionary ML - Specifications Techniques

## 1. API REST
Base URL locale : `http://localhost:8000`

### 1.1 Endpoints systeme
- `GET /` : metadonnees API
- `GET /health` : etat de sante

### 1.2 Endpoints utilisateurs
- `POST /api/users/` : creation compte
- `POST /api/users/login` : connexion
- `GET /api/users/{user_id}` : profil utilisateur
- `GET /api/users/?skip=0&limit=10` : leaderboard (tri score descendant)

### 1.3 Endpoints parties
- `POST /api/games/` : creation manche
- `GET /api/games/random-word` : mot aleatoire backend (legacy)
- `PUT /api/games/{game_id}` : mise a jour manche et finalisation session
- `GET /api/games/{game_id}` : details manche
- `GET /api/games/user/{user_id}` : historique manches utilisateur

### 1.4 Endpoints prediction
- `POST /api/predict` : inference image base64, retourne top-5 + confiance + latence
- `GET /api/categories` : categories exposees par le predicteur actif

## 2. Contrats de donnees (principaux schemas)

### 2.1 `UserCreate`
- `username: str`
- `email: EmailStr`
- `password: str`

### 2.2 `UserResponse`
- `id, username, email`
- `total_games, total_score, best_time`
- `created_at`

### 2.3 `GameUpdate`
- `guessed_correctly: bool`
- `time_taken: float`
- `predictions: List[{label, confidence}]`
- `drawing_data: Dict | null`
- `score: float`
- champs sessionnels optionnels (`finalize_session`, `session_total_score`, etc.)

### 2.4 `PredictionRequest`
- `image_data: str` (base64 data URL)
- `game_id` optionnel
- `model_key` optionnel (non exploite dans l'UI actuelle)

## 3. Modele de donnees SQL

### 3.1 Table `users`
- identite : `id`, `username`, `email`, `hashed_password`
- stats : `total_games`, `total_score`, `best_time`
- dates : `created_at`, `updated_at`

### 3.2 Table `games`
- relation : `user_id -> users.id`
- gameplay : `target_word`, `guessed_correctly`, `time_taken`, `score`
- traces : `predictions` (JSON), `drawing_data` (JSON)
- date : `created_at`

## 4. Logique frontend (regles de jeu)

### 4.1 Session
- 10 manches (`TOTAL_ROUNDS = 10`)
- 15 secondes par manche (`ROUND_DURATION = 15`)
- ordre aleatoire des mots depuis `/api/categories`

### 4.2 Succes d'une manche
Condition de validation :
- `top_prediction == targetWord`
- `confidence > 0.35`

### 4.3 Score
Par manche :
`score = max(0, 100 - 2 * temps_en_secondes)`

### 4.4 Fin de session
Le frontend envoie un `PUT /api/games/{id}` final avec `finalize_session=true` pour mettre a jour les statistiques utilisateur.

## 5. Specification ML

### 5.1 Training
- script : `ml_model/training/train_model.py`
- dataset : Quick Draw (`.npy`), categories dans `ml_model/training/download_data.py`
- architecture : CNN (3 blocs conv + tete fully connected)
- entree : dessin 64x64, 1 canal (grayscale)

### 5.2 Inference backend
- classe principale : `DrawingPredictor` (`backend/utils/ml_predictor.py`)
- pretraitement :
1. decode image base64,
2. grayscale + inversion (fond noir / trace blanc),
3. crop zone dessinee + marge,
4. padding carre,
5. resize 64x64,
6. passage modele PyTorch CPU.

### 5.3 Sortie
- top-k predictions (`label`, `confidence`)
- `processing_time` en secondes

## 6. Qualite et observabilite
- endpoint `GET /health` pour supervision simple,
- docs Swagger natives sur `/docs`,
- script `backend/test_api.py` pour tests manuels API.

## 7. Points techniques sensibles
- coherence checkpoint/categories,
- latence inference sous charge CPU,
- qualite du trace utilisateur (fort impact sur la prediction),
- absence actuelle de migration BDD versionnee.
