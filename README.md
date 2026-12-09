# Pictionary ML

![Partie en cours : le modèle reconnaît « clock »](docs/pictionary-partie.jpg)

Un CNN entraîné avec PyTorch sur 30 catégories de dessins (environ 97 % de précision en validation), servi en temps réel par une API FastAPI, avec un front React et PostgreSQL pour les comptes, parties et classements.

**Projet d'équipe, Télécom Saint-Étienne.**

![Courbes d'entraînement](docs/pictionary-entrainement.jpg)

---

# Pictionary ML

Application full-stack de reconnaissance de dessins en temps reel:
- frontend React (canvas interactif),
- backend FastAPI (API REST),
- PostgreSQL (utilisateurs + parties),
- modele avec PyTorch

## Fonctionnalites principales
- Authentification: inscription + login
- Mode invite (sans sauvegarde des stats)
- Sprint de 10 rounds, 15 secondes par round
- Predictions top-5 en temps reel
- 3 niveaux de difficulte:
  - `easy`: 10 categories
  - `medium`: 20 categories
  - `hard`: 30 categories
- Score global + stats par difficulte
- Leaderboard global ou filtre par difficulte

## Stack technique
- Frontend: React 18, Axios
- Backend: FastAPI, SQLAlchemy, Pydantic
- ML: PyTorch
- Database: PostgreSQL
- Infra locale: Docker Compose (optionnel)

## Demarrage local

### 1) Base PostgreSQL
```bash
psql -U postgres -c "CREATE DATABASE pictionary_db;"
```

### 2) Backend
```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn main:app --reload --port 8000
```

Variables importantes dans `backend/.env`:
- `DATABASE_URL`
- `MODEL_PATH`
- `CATEGORIES_PATH`
- `ALLOWED_ORIGINS`
- `SECRET_KEY`

### 3) Frontend
```bash
cd frontend
npm install
cp .env.example .env
npm start
```

Acces:
- Frontend: `http://localhost:3000`
- API: `http://localhost:8000`
- Swagger: `http://localhost:8000/docs`

## Demarrage Docker
```bash
docker-compose up -d --build
```

Services:
- frontend: `http://localhost:3000`
- backend: `http://localhost:8000`
- postgres: `localhost:5432`
- redis: `localhost:6379`

Arret:
```bash
docker-compose down
```

## API (resume)
- `POST /api/users/` - creer un utilisateur
- `POST /api/users/login` - login
- `GET /api/users/?limit=10&difficulty=easy|medium|hard` - leaderboard
- `POST /api/games/` - creer un round
- `PUT /api/games/{id}` - mettre a jour un round/session
- `POST /api/predict` - prediction (`difficulty` optionnel)
- `GET /api/categories?difficulty=easy|medium|hard` - categories disponibles
- `GET /health` - etat du backend

## Modele ML
- Architecture: CNN avec 3 blocs de convolution (filtres 32, 64, 128)
- Checkpoint principal: `ml_model/saved_models/drawing_classifier_30.pth`
- Categories:
  - `ml_model/data/categories_10.txt`
  - `ml_model/data/categories_20.txt`
  - `ml_model/data/categories.txt`

Pour entrainer:
```bash
cd ml_model/training
python download_data.py
python train_model.py
```

## Documentation projet (rendu)
La documentation finale est dans `docs/`:
1. `docs/01_PROJET_ET_ARCHITECTURE.md`
2. `docs/02_INSTALLATION_ET_EXPLOITATION.md`
3. `docs/03_SPECIFICATIONS_TECHNIQUES.md`
4. `docs/04_SOUTENANCE_ET_LIVRABLE.md`

## Structure utile
- `backend/` - API, modeles SQL, logique jeu/prediction
- `frontend/` - interface React (Game, Canvas, Profile)
- `ml_model/` - data Quick Draw, scripts training, checkpoints
- `scripts/` - scripts helper (setup/start/docker)
- `docs/` - documentation de rendu
