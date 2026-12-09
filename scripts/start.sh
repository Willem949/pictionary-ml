#!/bin/bash

echo "=========================================="
echo "Starting Pictionary ML"
echo "=========================================="

# Démarrer le backend en arrière-plan
echo "Starting backend..."
cd backend
source venv/bin/activate
uvicorn main:app --reload &
BACKEND_PID=$!
cd ..

sleep 3

# Démarrer le frontend en arrière-plan
echo "Starting frontend..."
cd frontend
npm start &
FRONTEND_PID=$!
cd ..

echo ""
echo "=========================================="
echo "Pictionary ML is running!"
echo "=========================================="
echo ""
echo "Backend:  http://localhost:8000"
echo "Frontend: http://localhost:3000"
echo "API Docs: http://localhost:8000/docs"
echo ""
echo "Press Ctrl+C to stop all services"
echo ""

# Fonction pour tuer les processus à l'arrêt
cleanup() {
    echo ""
    echo "Stopping services..."
    kill $BACKEND_PID 2>/dev/null
    kill $FRONTEND_PID 2>/dev/null
    echo "Services stopped."
    exit 0
}

trap cleanup INT TERM

# Attendre que l'utilisateur arrête les services
wait
