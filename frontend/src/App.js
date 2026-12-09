import React, { useState } from 'react';
import Game from './components/Game';
import UserProfile from './components/UserProfile';
import { createUser, loginUser } from './services/api';
import './styles/App.css';

function App() {
  const [currentUser, setCurrentUser] = useState(null);
  const [showProfile, setShowProfile] = useState(false);
  const [isLogin, setIsLogin] = useState(true);
  const [formData, setFormData] = useState({
    username: '',
    email: '',
    password: '',
  });
  const [gameStats, setGameStats] = useState(null);

  const handleInputChange = (e) => {
    setFormData({
      ...formData,
      [e.target.name]: e.target.value,
    });
  };

  const handleLogin = async (e) => {
    e.preventDefault();
    try {
      const user = await loginUser({
        username: formData.username,
        password: formData.password,
      });
      setCurrentUser(user);
      setFormData({ username: '', email: '', password: '' });
    } catch (error) {
      console.error('Login error:', error);
      alert(error.response?.data?.detail || 'Invalid username or password');
    }
  };

  const handleRegister = async (e) => {
    e.preventDefault();
    try {
      const user = await createUser(formData);
      setCurrentUser(user);
      setFormData({ username: '', email: '', password: '' });
    } catch (error) {
      console.error('Registration error:', error);
      alert(error.response?.data?.detail || 'Registration failed. Please try again.');
    }
  };

  const handleGuestMode = () => {
    setCurrentUser({
      id: null,
      username: 'Guest',
      email: '',
      total_games: 0,
      total_score: 0,
      best_time: null,
    });
  };

  const handleGameEnd = (stats) => {
    setGameStats(stats);
    setTimeout(() => setGameStats(null), 5000);
  };

  if (!currentUser) {
    return (
      <div className="App">
        <div className="auth-container">
          <div className="auth-card">
            <h1>Pictionary ML</h1>
            <p className="subtitle">Quick Draw with Machine Learning</p>

            <div className="auth-toggle">
              <button
                className={isLogin ? 'active' : ''}
                onClick={() => setIsLogin(true)}
              >
                Login
              </button>
              <button
                className={!isLogin ? 'active' : ''}
                onClick={() => setIsLogin(false)}
              >
                Sign Up
              </button>
            </div>

            {isLogin ? (
              <form onSubmit={handleLogin} className="auth-form">
                <input
                  type="text"
                  name="username"
                  placeholder="Username"
                  value={formData.username}
                  onChange={handleInputChange}
                  required
                />
                <input
                  type="password"
                  name="password"
                  placeholder="Password"
                  value={formData.password}
                  onChange={handleInputChange}
                  required
                />
                <button type="submit" className="btn-primary">
                  Login
                </button>
              </form>
            ) : (
              <form onSubmit={handleRegister} className="auth-form">
                <input
                  type="text"
                  name="username"
                  placeholder="Username"
                  value={formData.username}
                  onChange={handleInputChange}
                  required
                />
                <input
                  type="email"
                  name="email"
                  placeholder="Email"
                  value={formData.email}
                  onChange={handleInputChange}
                  required
                />
                <input
                  type="password"
                  name="password"
                  placeholder="Password"
                  value={formData.password}
                  onChange={handleInputChange}
                  required
                />
                <button type="submit" className="btn-primary">
                  Create Account
                </button>
              </form>
            )}

            <div className="guest-mode">
              <button onClick={handleGuestMode} className="btn-guest">
                Play as Guest
              </button>
              <p className="guest-note">Try the game without creating an account (scores not registered)</p>
            </div>

            <div className="features">
              <h3>Features</h3>
              <ul>
                <li>Draw and let AI guess your drawing</li>
                <li>Real-time predictions with CNN</li>
                <li>Score tracking and leaderboards</li>
                <li>Challenge yourself with various objects</li>
              </ul>
            </div>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="App">
      <header className="app-header">
        <h1>Pictionary ML</h1>
        <div className="header-actions">
          <span className="welcome">
            Welcome, {currentUser.username}!
            {currentUser.id === null && <span className="guest-badge"> (Guest)</span>}
          </span>
          {currentUser.id !== null && (
            <button
              onClick={() => setShowProfile(!showProfile)}
              className="btn-secondary"
            >
              {showProfile ? 'Play Game' : 'View Profile'}
            </button>
          )}
        </div>
      </header>

      <main className="app-main">
        {gameStats && (
          <div className={`game-notification ${gameStats.success ? 'success' : 'failure'}`}>
            {gameStats.success
              ? `Success! Time: ${gameStats.time.toFixed(1)}s | Score: ${gameStats.score.toFixed(0)}`
              : `Better luck next time! The word was "${gameStats.word}"`}
          </div>
        )}

        {showProfile ? (
          <UserProfile userId={currentUser.id} />
        ) : (
          <Game userId={currentUser.id} onGameEnd={handleGameEnd} />
        )}
      </main>

      <footer className="app-footer">
        <p>Powered by TensorFlow & Quick Draw Dataset</p>
      </footer>
    </div>
  );
}

export default App;
