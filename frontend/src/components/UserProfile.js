import React, { useState, useEffect } from 'react';
import { getUser, getLeaderboard } from '../services/api';
import '../styles/UserProfile.css';

const UserProfile = ({ userId }) => {
  const [user, setUser] = useState(null);
  const [leaderboard, setLeaderboard] = useState([]);
  const [activeTab, setActiveTab] = useState('stats');
  const [selectedDifficulty, setSelectedDifficulty] = useState(null); // null for overall, 'easy', 'medium', 'hard'

  useEffect(() => {
    loadUserData();
    loadLeaderboard(null);
  }, [userId]);

  const loadUserData = async () => {
    try {
      const userData = await getUser(userId);
      setUser(userData);
    } catch (error) {
      console.error('Error loading user:', error);
    }
  };

  const loadLeaderboard = async (difficulty) => {
    try {
      const data = await getLeaderboard(10, difficulty);
      setLeaderboard(data);
      setSelectedDifficulty(difficulty);
    } catch (error) {
      console.error('Error loading leaderboard:', error);
    }
  };

  if (!user) {
    return <div className="loading">Loading...</div>;
  }

  return (
    <div className="user-profile">
      <div className="profile-header">
        <h2>{user.username}</h2>
        <p className="user-email">{user.email}</p>
      </div>

      <div className="profile-tabs">
        <button
          className={`tab ${activeTab === 'stats' ? 'active' : ''}`}
          onClick={() => setActiveTab('stats')}
        >
          Stats
        </button>
        <button
          className={`tab ${activeTab === 'leaderboard' ? 'active' : ''}`}
          onClick={() => setActiveTab('leaderboard')}
        >
          Leaderboard
        </button>
      </div>

      {activeTab === 'stats' && (
        <div className="stats-panel">
          <div className="difficulty-section">
            <h3>🟢 Easy</h3>
            <div className="stat-cards-row">
              <div className="stat-card">
                <div className="stat-value">{user.easy_games}</div>
                <div className="stat-label">Games</div>
              </div>
              <div className="stat-card">
                <div className="stat-value">{user.easy_score.toFixed(0)}</div>
                <div className="stat-label">Score</div>
              </div>
              <div className="stat-card">
                <div className="stat-value">
                  {user.easy_best_time ? `${user.easy_best_time.toFixed(1)}s` : 'N/A'}
                </div>
                <div className="stat-label">Best Time</div>
              </div>
              <div className="stat-card">
                <div className="stat-value">
                  {user.easy_games > 0
                    ? (user.easy_score / user.easy_games).toFixed(1)
                    : '0'}
                </div>
                <div className="stat-label">Avg Score</div>
              </div>
            </div>
          </div>

          <div className="difficulty-section">
            <h3>🟡 Medium</h3>
            <div className="stat-cards-row">
              <div className="stat-card">
                <div className="stat-value">{user.medium_games}</div>
                <div className="stat-label">Games</div>
              </div>
              <div className="stat-card">
                <div className="stat-value">{user.medium_score.toFixed(0)}</div>
                <div className="stat-label">Score</div>
              </div>
              <div className="stat-card">
                <div className="stat-value">
                  {user.medium_best_time ? `${user.medium_best_time.toFixed(1)}s` : 'N/A'}
                </div>
                <div className="stat-label">Best Time</div>
              </div>
              <div className="stat-card">
                <div className="stat-value">
                  {user.medium_games > 0
                    ? (user.medium_score / user.medium_games).toFixed(1)
                    : '0'}
                </div>
                <div className="stat-label">Avg Score</div>
              </div>
            </div>
          </div>

          <div className="difficulty-section">
            <h3>🔴 Hard</h3>
            <div className="stat-cards-row">
              <div className="stat-card">
                <div className="stat-value">{user.hard_games}</div>
                <div className="stat-label">Games</div>
              </div>
              <div className="stat-card">
                <div className="stat-value">{user.hard_score.toFixed(0)}</div>
                <div className="stat-label">Score</div>
              </div>
              <div className="stat-card">
                <div className="stat-value">
                  {user.hard_best_time ? `${user.hard_best_time.toFixed(1)}s` : 'N/A'}
                </div>
                <div className="stat-label">Best Time</div>
              </div>
              <div className="stat-card">
                <div className="stat-value">
                  {user.hard_games > 0
                    ? (user.hard_score / user.hard_games).toFixed(1)
                    : '0'}
                </div>
                <div className="stat-label">Avg Score</div>
              </div>
            </div>
          </div>

          <div className="difficulty-section">
            <h3>📊 Overall Stats</h3>
            <div className="stat-cards-row">
              <div className="stat-card">
                <div className="stat-value">{user.total_games}</div>
                <div className="stat-label">Total Games</div>
              </div>
              <div className="stat-card">
                <div className="stat-value">{user.total_score.toFixed(0)}</div>
                <div className="stat-label">Total Score</div>
              </div>
              <div className="stat-card">
                <div className="stat-value">
                  {user.best_time ? `${user.best_time.toFixed(1)}s` : 'N/A'}
                </div>
                <div className="stat-label">Best Time</div>
              </div>
              <div className="stat-card">
                <div className="stat-value">
                  {user.total_games > 0
                    ? (user.total_score / user.total_games).toFixed(1)
                    : '0'}
                </div>
                <div className="stat-label">Avg Score</div>
              </div>
            </div>
          </div>
        </div>
      )}

      {activeTab === 'leaderboard' && (
        <>
          <div className="leaderboard-difficulty-tabs">
            <button
              className={`diff-tab ${selectedDifficulty === null ? 'active' : ''}`}
              onClick={() => loadLeaderboard(null)}
            >
              📊 Overall
            </button>
            <button
              className={`diff-tab ${selectedDifficulty === 'easy' ? 'active' : ''}`}
              onClick={() => loadLeaderboard('easy')}
            >
              🟢 Easy
            </button>
            <button
              className={`diff-tab ${selectedDifficulty === 'medium' ? 'active' : ''}`}
              onClick={() => loadLeaderboard('medium')}
            >
              🟡 Medium
            </button>
            <button
              className={`diff-tab ${selectedDifficulty === 'hard' ? 'active' : ''}`}
              onClick={() => loadLeaderboard('hard')}
            >
              🔴 Hard
            </button>
          </div>

          <div className="leaderboard-panel">
            <table className="leaderboard-table">
              <thead>
                <tr>
                  <th>Rank</th>
                  <th>Player</th>
                  <th>Games</th>
                  <th>Score</th>
                  <th>Avg Score</th>
                  <th>Best Time</th>
                </tr>
              </thead>
              <tbody>
                {leaderboard.map((player, index) => {
                  let games, score, best_time;
                  if (selectedDifficulty === 'easy') {
                    games = player.easy_games;
                    score = player.easy_score;
                    best_time = player.easy_best_time;
                  } else if (selectedDifficulty === 'medium') {
                    games = player.medium_games;
                    score = player.medium_score;
                    best_time = player.medium_best_time;
                  } else if (selectedDifficulty === 'hard') {
                    games = player.hard_games;
                    score = player.hard_score;
                    best_time = player.hard_best_time;
                  } else {
                    games = player.total_games;
                    score = player.total_score;
                    best_time = player.best_time;
                  }

                  return (
                    <tr
                      key={player.id}
                      className={player.id === userId ? 'current-user' : ''}
                    >
                      <td>{index + 1}</td>
                      <td>{player.username}</td>
                      <td>{games}</td>
                      <td>{score.toFixed(0)}</td>
                      <td>{games > 0 ? (score / games).toFixed(1) : '0'}</td>
                      <td>{best_time ? `${best_time.toFixed(1)}s` : 'N/A'}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
};

export default UserProfile;
