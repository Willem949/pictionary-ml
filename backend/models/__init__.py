"""
Models package: expose SQLAlchemy models for easy import.
"""

from .user import User
from .game import Game

__all__ = ["User", "Game"]
