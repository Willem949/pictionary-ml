from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from database.config import engine, Base
from api import users, games, predictions
import os
from dotenv import load_dotenv

load_dotenv()
print("Loaded environment variables:")
print(f"  DATABASE_URL set: {'DATABASE_URL' in os.environ}")
print(f"  ALLOWED_ORIGINS: {os.getenv('ALLOWED_ORIGINS')}" )

try:
    Base.metadata.create_all(bind=engine)
    print("Database tables created (or already exist)")
except Exception as e:
    print(f"Warning: could not create DB tables at startup: {e}")
    print("The server will continue to run but DB operations may fail until DATABASE_URL is corrected and DB is reachable.")

app = FastAPI(
    title="Pictionary ML API",
    description="API for Quick Draw clone with machine learning",
    version="1.0.0"
)

ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(users.router)
app.include_router(games.router)
app.include_router(predictions.router)

# Initialize ML predictors (loads models and categories) and print status
try:
    from api import predictions as _pred
    _pred.init_all_predictors()
except Exception as e:
    print(f"Warning: could not initialize predictors at startup: {e}")

@app.get("/")
def root():
    return {
        "message": "Pictionary ML API",
        "version": "1.0.0",
        "docs": "/docs"
    }

@app.get("/health")
def health_check():
    return {"status": "healthy"}
