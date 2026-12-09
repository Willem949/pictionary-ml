from sqlalchemy import Column, Integer, String, DateTime, Float, Boolean, ForeignKey, JSON
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
from database.config import Base

class Game(Base):
    __tablename__ = "games"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    target_word = Column(String, nullable=False)
    guessed_correctly = Column(Boolean, default=False)
    time_taken = Column(Float, nullable=True)
    predictions = Column(JSON, nullable=True)
    drawing_data = Column(JSON, nullable=True)
    score = Column(Float, default=0.0)
    difficulty = Column(String, default="hard")  # 'easy', 'medium', or 'hard'
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    user = relationship("User", backref="games")
