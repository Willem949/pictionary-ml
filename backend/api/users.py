from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from database.config import get_db
from models.user import User
from models.schemas import UserCreate, UserLogin, UserResponse
from utils.auth import get_password_hash, verify_password
from typing import List, Optional

router = APIRouter(prefix="/api/users", tags=["users"])

@router.post("/login", response_model=UserResponse)
def login_user(login_data: UserLogin, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.username == login_data.username).first()
    if not user or not verify_password(login_data.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid username or password")
    return user

@router.post("/", response_model=UserResponse)
def create_user(user: UserCreate, db: Session = Depends(get_db)):
    db_user = db.query(User).filter(User.email == user.email).first()
    if db_user:
        raise HTTPException(status_code=400, detail="Email already registered")

    db_user = db.query(User).filter(User.username == user.username).first()
    if db_user:
        raise HTTPException(status_code=400, detail="Username already taken")

    hashed_password = get_password_hash(user.password)
    db_user = User(
        username=user.username,
        email=user.email,
        hashed_password=hashed_password
    )
    db.add(db_user)
    db.commit()
    db.refresh(db_user)
    return db_user

@router.get("/{user_id}", response_model=UserResponse)
def get_user(user_id: int, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.id == user_id).first()
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    return user

@router.get("/", response_model=List[UserResponse])
def get_leaderboard(skip: int = 0, limit: int = 10, difficulty: Optional[str] = None, db: Session = Depends(get_db)):
    """
    Get leaderboard. 
    
    Parameters:
    - difficulty: Optional['easy', 'medium', 'hard']. If provided, sorts by that difficulty's score.
                 If not provided, sorts by total_score.
    - skip: Number of users to skip (pagination)
    - limit: Maximum number of users to return
    """
    if difficulty == "easy":
        users = db.query(User).order_by(User.easy_score.desc()).offset(skip).limit(limit).all()
    elif difficulty == "medium":
        users = db.query(User).order_by(User.medium_score.desc()).offset(skip).limit(limit).all()
    elif difficulty == "hard":
        users = db.query(User).order_by(User.hard_score.desc()).offset(skip).limit(limit).all()
    else:
        # Default to total score if no difficulty specified
        users = db.query(User).order_by(User.total_score.desc()).offset(skip).limit(limit).all()
    return users
