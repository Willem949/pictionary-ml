from pydantic import BaseModel, EmailStr
from typing import Optional, List, Dict, Union
from datetime import datetime

class UserCreate(BaseModel):
    username: str
    email: EmailStr
    password: str

class UserLogin(BaseModel):
    username: str
    password: str

class DifficultyStatsResponse(BaseModel):
    games: int
    score: float
    best_time: Optional[float]

class UserResponse(BaseModel):
    id: int
    username: str
    email: str
    total_games: int
    total_score: float
    best_time: Optional[float]
    easy_games: int
    easy_score: float
    easy_best_time: Optional[float]
    medium_games: int
    medium_score: float
    medium_best_time: Optional[float]
    hard_games: int
    hard_score: float
    hard_best_time: Optional[float]
    created_at: datetime

    class Config:
        from_attributes = True

class GameCreate(BaseModel):
    user_id: int
    target_word: str

class GameUpdate(BaseModel):
    guessed_correctly: bool
    time_taken: float
    predictions: List[Dict[str, Union[str, float]]]
    drawing_data: Optional[Dict]
    score: float
    difficulty: Optional[str] = "hard"  # 'easy', 'medium', 'hard'
    finalize_session: Optional[bool] = False
    session_total_games: Optional[int] = None
    session_total_score: Optional[float] = None
    session_best_time: Optional[float] = None
    session_perfect: Optional[bool] = False

class GameResponse(BaseModel):
    id: int
    user_id: int
    target_word: str
    guessed_correctly: bool
    time_taken: Optional[float]
    score: float
    created_at: datetime

    class Config:
        from_attributes = True

class PredictionRequest(BaseModel):
    image_data: str
    game_id: Optional[int] = None
    difficulty: Optional[str] = None  # 'easy', 'medium', 'hard' to match difficulty level

class PredictionResult(BaseModel):
    label: str
    confidence: float

class PredictionResponse(BaseModel):
    predictions: List[PredictionResult]
    top_prediction: str
    confidence: float
    processing_time: float
