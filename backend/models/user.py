from sqlalchemy import Column, Integer, String, DateTime, Float
from sqlalchemy.sql import func
from database.config import Base

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True, nullable=False)
    email = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    
    # Total stats (legacy, kept for backward compatibility)
    total_games = Column(Integer, default=0)
    total_score = Column(Float, default=0.0)
    best_time = Column(Float, nullable=True)
    
    # Easy difficulty stats
    easy_games = Column(Integer, default=0)
    easy_score = Column(Float, default=0.0)
    easy_best_time = Column(Float, nullable=True)
    
    # Medium difficulty stats
    medium_games = Column(Integer, default=0)
    medium_score = Column(Float, default=0.0)
    medium_best_time = Column(Float, nullable=True)
    
    # Hard difficulty stats
    hard_games = Column(Integer, default=0)
    hard_score = Column(Float, default=0.0)
    hard_best_time = Column(Float, nullable=True)
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
