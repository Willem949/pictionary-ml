#!/bin/bash

echo "=========================================="
echo "Starting Pictionary ML with Docker"
echo "=========================================="

# Vérifier que Docker est installé
if ! command -v docker &> /dev/null; then
    echo "Error: Docker is not installed"
    exit 1
fi

if ! command -v docker-compose &> /dev/null; then
    echo "Error: Docker Compose is not installed"
    exit 1
fi

# Créer le fichier .env si nécessaire
if [ ! -f ".env" ]; then
    echo "Creating .env file..."
    cat > .env << EOF
SECRET_KEY=$(openssl rand -hex 32)
DATABASE_URL=postgresql://pictionary_user:pictionary_pass@postgres:5432/pictionary_db
REDIS_URL=redis://redis:6379
EOF
fi

# Démarrer les services
echo "Building and starting services..."
docker-compose up -d --build

echo ""
echo "Waiting for services to be ready..."
sleep 10

# Vérifier que les services sont lancés
echo ""
echo "Checking services status..."
docker-compose ps

echo ""
echo "=========================================="
echo "Pictionary ML is running!"
echo "=========================================="
echo ""
echo "Backend:  http://localhost:8000"
echo "Frontend: http://localhost:3000"
echo "API Docs: http://localhost:8000/docs"
echo ""
echo "To view logs: docker-compose logs -f"
echo "To stop:      docker-compose down"
echo ""
