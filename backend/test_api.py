import requests
import json
import base64
from PIL import Image, ImageDraw
import io

BASE_URL = "http://localhost:8000"

def create_test_image():
    """Créer une image de test simple (cercle)"""
    img = Image.new('RGB', (400, 400), color='white')
    draw = ImageDraw.Draw(img)
    draw.ellipse([100, 100, 300, 300], fill='black')

    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/png;base64,{img_str}"

def test_health():
    print("Testing /health endpoint...")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}\n")

def test_create_user():
    print("Testing user creation...")
    user_data = {
        "username": "test_user_" + str(int(time.time())),
        "email": f"test_{int(time.time())}@example.com",
        "password": "testpassword123"
    }
    response = requests.post(f"{BASE_URL}/api/users/", json=user_data)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}\n")
    return response.json()

def test_random_word():
    print("Testing random word...")
    response = requests.get(f"{BASE_URL}/api/games/random-word")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}\n")
    return response.json()["word"]

def test_create_game(user_id, word):
    print(f"Testing game creation for user {user_id}...")
    game_data = {
        "user_id": user_id,
        "target_word": word
    }
    response = requests.post(f"{BASE_URL}/api/games/", json=game_data)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}\n")
    return response.json()

def test_prediction():
    print("Testing prediction...")
    image_data = create_test_image()
    prediction_data = {
        "image_data": image_data
    }
    response = requests.post(f"{BASE_URL}/api/predict", json=prediction_data)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}\n")
    return response.json()

def test_leaderboard():
    print("Testing leaderboard...")
    response = requests.get(f"{BASE_URL}/api/users/?limit=5")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}\n")

def main():
    import time

    print("=" * 50)
    print("Pictionary ML API Tests")
    print("=" * 50 + "\n")

    try:
        test_health()

        user = test_create_user()
        user_id = user["id"]

        word = test_random_word()

        game = test_create_game(user_id, word)

        test_prediction()

        test_leaderboard()

        print("=" * 50)
        print("All tests completed!")
        print("=" * 50)

    except Exception as e:
        print(f"Error during testing: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
