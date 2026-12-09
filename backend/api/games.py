from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from database.config import get_db
from models.game import Game
from models.user import User
from models.schemas import GameCreate, GameUpdate, GameResponse
from typing import List
import random

router = APIRouter(prefix="/api/games", tags=["games"])

WORD_CATEGORIES = [
    "cat", "apple", "chair", "car", "guitar",
    "tree", "house", "hat", "basketball", "circle"
]

@router.post("/", response_model=GameResponse)
def create_game(game: GameCreate, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.id == game.user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    db_game = Game(
        user_id=game.user_id,
        target_word=game.target_word
    )
    db.add(db_game)
    db.commit()
    db.refresh(db_game)
    return db_game

@router.get("/random-word")
def get_random_word():
    word = random.choice(WORD_CATEGORIES)
    return {"word": word}

@router.put("/{game_id}", response_model=GameResponse)
def update_game(game_id: int, game_update: GameUpdate, db: Session = Depends(get_db)):
    db_game = db.query(Game).filter(Game.id == game_id).first()
    if not db_game:
        raise HTTPException(status_code=404, detail="Game not found")

    db_game.guessed_correctly = game_update.guessed_correctly
    db_game.time_taken = game_update.time_taken
    db_game.predictions = game_update.predictions
    db_game.drawing_data = game_update.drawing_data
    db_game.score = game_update.score
    db_game.difficulty = game_update.difficulty or "hard"

    user = db.query(User).filter(User.id == db_game.user_id).first()

    if user and getattr(game_update, "finalize_session", False):
        # Get difficulty level
        difficulty = game_update.difficulty or "hard"
        
        # increment total games by provided session_total_games (frontend sends 1 per finished session)
        inc_games = game_update.session_total_games or 1
        user.total_games = (user.total_games or 0) + inc_games
        user.total_score = (user.total_score or 0.0) + (game_update.session_total_score or 0.0)
        
        # Update stats based on difficulty
        if difficulty == "easy":
            user.easy_games = (user.easy_games or 0) + inc_games
            user.easy_score = (user.easy_score or 0.0) + (game_update.session_total_score or 0.0)
            if getattr(game_update, "session_best_time", None) is not None:
                if user.easy_best_time is None or game_update.session_best_time < user.easy_best_time:
                    user.easy_best_time = game_update.session_best_time
        elif difficulty == "medium":
            user.medium_games = (user.medium_games or 0) + inc_games
            user.medium_score = (user.medium_score or 0.0) + (game_update.session_total_score or 0.0)
            if getattr(game_update, "session_best_time", None) is not None:
                if user.medium_best_time is None or game_update.session_best_time < user.medium_best_time:
                    user.medium_best_time = game_update.session_best_time
        elif difficulty == "hard":
            user.hard_games = (user.hard_games or 0) + inc_games
            user.hard_score = (user.hard_score or 0.0) + (game_update.session_total_score or 0.0)
            if getattr(game_update, "session_best_time", None) is not None:
                if user.hard_best_time is None or game_update.session_best_time < user.hard_best_time:
                    user.hard_best_time = game_update.session_best_time
        
        # Also update overall best_time if provided
        if getattr(game_update, "session_best_time", None) is not None:
            if user.best_time is None or game_update.session_best_time < user.best_time:
                user.best_time = game_update.session_best_time

    db.commit()
    db.refresh(db_game)
    if user:
        db.refresh(user)
    return db_game

@router.get("/{game_id}", response_model=GameResponse)
def get_game(game_id: int, db: Session = Depends(get_db)):
    game = db.query(Game).filter(Game.id == game_id).first()
    if game is None:
        raise HTTPException(status_code=404, detail="Game not found")
    return game

@router.get("/user/{user_id}", response_model=List[GameResponse])
def get_user_games(user_id: int, skip: int = 0, limit: int = 10, db: Session = Depends(get_db)):
    games = db.query(Game).filter(Game.user_id == user_id).order_by(Game.created_at.desc()).offset(skip).limit(limit).all()
    return games
