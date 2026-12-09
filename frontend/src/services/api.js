import axios from 'axios';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
});

export const createUser = async (userData) => {
  const response = await api.post('/api/users/', userData);
  return response.data;
};

export const loginUser = async (loginData) => {
  const response = await api.post('/api/users/login', loginData);
  return response.data;
};

export const getUser = async (userId) => {
  const response = await api.get(`/api/users/${userId}`);
  return response.data;
};

export const getLeaderboard = async (limit = 10, difficulty = null) => {
  let url = `/api/users/?limit=${limit}`;
  if (difficulty) {
    url += `&difficulty=${difficulty}`;
  }
  const response = await api.get(url);
  return response.data;
};

export const createGame = async (userId, targetWord) => {
  const response = await api.post('/api/games/', {
    user_id: userId,
    target_word: targetWord,
  });
  return response.data;
};

export const updateGame = async (gameId, gameData) => {
  const response = await api.put(`/api/games/${gameId}`, gameData);
  return response.data;
};

export const getRandomWord = async () => {
  const response = await api.get('/api/games/random-word');
  return response.data.word;
};

export const predictDrawing = async (imageData, difficulty = null) => {
  const payload = {
    image_data: imageData,
  };
  if (difficulty) {
    payload.difficulty = difficulty;
  }
  const response = await api.post('/api/predict', payload);
  return response.data;
};

export const getCategories = async (difficulty = null) => {
  let url = '/api/categories';
  if (difficulty) {
    url += `?difficulty=${difficulty}`;
  }
  const response = await api.get(url);
  return response.data.categories;
};

export default api;
