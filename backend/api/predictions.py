from fastapi import APIRouter, HTTPException
from models.schemas import PredictionRequest, PredictionResponse
from utils.ml_predictor import DrawingPredictor
import os
from pathlib import Path
from typing import Iterable, Optional

router = APIRouter(prefix="/api", tags=["predictions"])

# backend root:
# - local dev: <repo>/backend
# - docker compose: /app
BACKEND_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_ROOT.parent

DEFAULT_MODEL_NAME = "drawing_classifier_30.pth"
DEFAULT_CATEGORIES_NAME = "categories.txt"


def _resolve_optional_path(path_value: Optional[str]) -> Optional[Path]:
    if not path_value:
        return None

    candidate = Path(path_value).expanduser()
    if candidate.is_absolute():
        return candidate
    return (BACKEND_ROOT / candidate).resolve()


def _first_existing(paths: Iterable[Optional[Path]]) -> Optional[Path]:
    for path in paths:
        if path is not None and path.exists():
            return path
    return None


def _resolve_model_path() -> Path:
    env_model = _resolve_optional_path(os.getenv("MODEL_PATH"))
    candidates = [
        env_model,
        BACKEND_ROOT / "ml_model" / "saved_models" / DEFAULT_MODEL_NAME,
        PROJECT_ROOT / "ml_model" / "saved_models" / DEFAULT_MODEL_NAME,
        Path("/app/ml_model/saved_models") / DEFAULT_MODEL_NAME,
        Path("/ml_model/saved_models") / DEFAULT_MODEL_NAME,
    ]

    existing = _first_existing(candidates)
    if existing is not None:
        return existing

    # Keep a deterministic path even before training creates the file.
    return candidates[2] if candidates[2] is not None else (PROJECT_ROOT / "ml_model" / "saved_models" / DEFAULT_MODEL_NAME)


def _resolve_categories_path(categories_filename: Optional[str] = None) -> Path:
    """Resolve categories file path. If categories_filename is provided, use that instead of default."""
    target_filename = categories_filename or os.getenv("CATEGORIES_NAME", DEFAULT_CATEGORIES_NAME)
    env_categories = _resolve_optional_path(os.getenv("CATEGORIES_PATH"))
    candidates = [
        env_categories,
        BACKEND_ROOT / "ml_model" / "data" / target_filename,
        PROJECT_ROOT / "ml_model" / "data" / target_filename,
        Path("/app/ml_model/data") / target_filename,
        Path("/ml_model/data") / target_filename,
        BACKEND_ROOT / "ml_model" / "saved_models" / target_filename,
        PROJECT_ROOT / "ml_model" / "saved_models" / target_filename,
        Path("/app/ml_model/saved_models") / target_filename,
        Path("/ml_model/saved_models") / target_filename,
    ]

    existing = _first_existing(candidates)
    if existing is not None:
        return existing

    return candidates[2] if candidates[2] is not None else (PROJECT_ROOT / "ml_model" / "data" / target_filename)


MODEL_PATH = _resolve_model_path()
CATEGORIES_PATH = _resolve_categories_path()

# Cache predictors by categories filename to support multiple difficulty levels
_predictors_cache = {}  # {categories_filename: (predictor, model_mtime)}
_predictor = None
_predictor_model_mtime = None
_predictor_model_path = None


def _get_model_mtime(path: Path) -> Optional[float]:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def get_predictor(categories_filename: Optional[str] = None) -> DrawingPredictor:
    """
    Get a drawing predictor for the specified categories file.
    
    Args:
        categories_filename: Name of the categories file (e.g., 'categories.txt', 'categories_10.txt')
                           If None, uses default (categories.txt for 30 classes)
    
    Returns:
        DrawingPredictor instance for the requested categories
    """
    global _predictors_cache
    
    # Default to hard (30 classes) if not specified
    categories_filename = categories_filename or DEFAULT_CATEGORIES_NAME
    
    model_path = _resolve_model_path()
    categories_path = _resolve_categories_path(categories_filename)
    current_mtime = _get_model_mtime(model_path)
    
    # Check if we have a cached predictor for this categories file
    if categories_filename in _predictors_cache:
        cached_predictor, cached_mtime = _predictors_cache[categories_filename]
        # If model hasn't changed, return cached version
        if cached_mtime == current_mtime and cached_predictor.model is not None:
            return cached_predictor
    
    # Create new predictor for this categories file
    print(f"Loading predictor with {categories_filename}")
    predictor = DrawingPredictor(str(model_path), str(categories_path))
    _predictors_cache[categories_filename] = (predictor, current_mtime)
    
    return predictor


def init_all_predictors():
    """Load all difficulty level predictors and print status."""
    categories_files = [
        ('easy', 'categories_10.txt'),
        ('medium', 'categories_20.txt'),
        ('hard', 'categories.txt'),
    ]
    
    for difficulty, filename in categories_files:
        try:
            pred = get_predictor(filename)
            loaded = pred.model is not None
            print(
                f"Predictor '{difficulty}' ({filename}): model_loaded={loaded}, categories={len(pred.categories)}, "
                f"model_path={pred.model_path}"
            )
        except Exception as e:
            print(f"Error initializing {difficulty}-level predictor: {e}")


@router.post("/predict", response_model=PredictionResponse)
async def predict_drawing(request: PredictionRequest):
    try:
        # Map difficulty to categories filename
        difficulty_map = {
            'easy': 'categories_10.txt',
            'medium': 'categories_20.txt',
            'hard': 'categories.txt',
        }
        
        # Use the difficulty from request, or default to hard
        categories_filename = difficulty_map.get(request.difficulty, 'categories.txt')
        
        predictor = get_predictor(categories_filename)
        predictions, processing_time = predictor.predict(request.image_data, top_k=5)

        if not predictions:
            raise HTTPException(status_code=500, detail="Model prediction failed")

        return PredictionResponse(
            predictions=predictions,
            top_prediction=predictions[0]["label"],
            confidence=predictions[0]["confidence"],
            processing_time=processing_time,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@router.get("/categories")
async def get_categories(difficulty: str = None):
    """
    Get categories for the selected difficulty level.
    
    difficulty: 'easy' (10 classes), 'medium' (20 classes), 'hard' (30 classes), or None for default
    """
    # Map difficulty levels to category files
    difficulty_map = {
        'easy': 'categories_10.txt',
        'medium': 'categories_20.txt',
        'hard': 'categories.txt',
    }
    
    # Default to hard (30 classes) if no difficulty specified
    categories_file = difficulty_map.get(difficulty, 'categories.txt')
    
    predictor = get_predictor(categories_file)
    return {
        "categories": predictor.categories,
        "difficulty": difficulty or 'hard',
        "num_categories": len(predictor.categories),
        "model_loaded": predictor.model is not None,
        "model_path": predictor.model_path,
    }
