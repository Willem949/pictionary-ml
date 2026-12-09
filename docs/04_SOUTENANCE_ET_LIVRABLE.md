# Projet Pictionary ML - Soutenance et Livrable

## 1. Objet du document
Ce document sert de support de rendu :
- plan de demonstration,
- checklist de verification,
- bilan du livrable,
- limites et perspectives.

## 2. Livrable fourni

### 2.1 Composants logiciels
- `backend/` : API FastAPI + SQLAlchemy + inference ML
- `frontend/` : interface React (auth, jeu, profil)
- `ml_model/` : scripts d'entrainement + donnees/categories + checkpoints
- `docker-compose.yml` : orchestration des services
- `scripts/` : automatisation setup/lancement

### 2.2 Documentation consolidee
- `docs/01_PROJET_ET_ARCHITECTURE.md`
- `docs/02_INSTALLATION_ET_EXPLOITATION.md`
- `docs/03_SPECIFICATIONS_TECHNIQUES.md`
- `docs/04_SOUTENANCE_ET_LIVRABLE.md`

## 3. Scenario de demonstration (10-12 minutes)

### 3.1 Preparation
- verifier backend et frontend demarres,
- verifier `GET /health` et `GET /api/categories`,
- preparer un compte de test.

### 3.2 Deroule conseille
1. Presenter le besoin et l'architecture globale (1-2 min).
2. Montrer le login/inscription puis lancement d'un sprint (2 min).
3. Realiser 2-3 manches en direct avec prediction temps reel (3 min).
4. Montrer la fin de session, score, et le profil utilisateur (2 min).
5. Ouvrir Swagger `/docs` et decrire les endpoints cles (2 min).
6. Conclure sur limites et ameliorations (1-2 min).

## 4. Checklist de rendu

### 4.1 Technique
- [ ] Backend accessible sur `:8000`
- [ ] Frontend accessible sur `:3000`
- [ ] PostgreSQL fonctionnel
- [ ] Endpoint `/health` OK
- [ ] Endpoint `/api/categories` retourne une liste
- [ ] Prediction operationnelle sur au moins un exemple de dessin

### 4.2 Fonctionnel
- [ ] Creation de compte fonctionnelle
- [ ] Connexion fonctionnelle
- [ ] Sprint 10 manches jouable
- [ ] Score calcule et persiste
- [ ] Leaderboard visible

### 4.3 Documentation
- [ ] Les 4 documents sont fournis et coherents
- [ ] Les versions techniques mentionnees sont alignées avec le code
- [ ] Les commandes de lancement sont testees

## 5. Limites connues
- Pas d'authentification JWT/token.
- Pas de migration BDD versionnee (Alembic non integre).
- Inference CPU uniquement.
- Sensibilite a la qualite du dessin (traits trop faibles/ambigus).
- Quelques textes UI mentionnent encore TensorFlow alors que le backend est PyTorch.

## 6. Ameliorations proposees
- Ajouter JWT + gestion de session securisee.
- Ajouter Alembic pour versionner la base.
- Ajouter cache prediction (Redis) et instrumentation latence.
- Export ONNX/TorchScript pour optimisation inference.
- Ajouter jeu multijoueur et historique detaille par session.

## 7. Conclusion
Le livrable couvre une chaine complete et demonstrable de bout en bout :
interface interactive, backend API, persistance relationnelle et intelligence artificielle embarquee.
La structure documentaire est volontairement reduite a 4 fichiers pour faciliter l'evaluation academique.
