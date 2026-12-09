import React, { useState, useEffect, useCallback, useRef } from 'react';
import Canvas from './Canvas';
import { createGame, updateGame, getCategories, predictDrawing } from '../services/api';
import '../styles/Game.css';

const ROUND_DURATION = 15;
const TOTAL_ROUNDS = 10;
const SUCCESS_CONFIDENCE_THRESHOLD = 0.35;
const FALLBACK_CATEGORIES = [
  'apple',
  'airplane',
  'bicycle',
  'book',
  'chair',
  'flower',
  'guitar',
  'key',
  'pizza',
  'umbrella',
];

const shuffleArray = (items) => {
  const array = [...items];
  for (let i = array.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [array[i], array[j]] = [array[j], array[i]];
  }
  return array;
};

const Confetti = () => {
  const colors = ['#ff6b6b', '#ffd93d', '#6bcb77', '#4d96ff', '#9d4edd'];
  const pieces = Array.from({ length: 70 });

  return (
    <div className="confetti-wrapper">
      {pieces.map((_, index) => (
        <span
          key={index}
          className="confetti-piece"
          style={{
            left: `${Math.random() * 100}%`,
            animationDelay: `${Math.random()}s`,
            backgroundColor: colors[index % colors.length],
          }}
        />
      ))}
    </div>
  );
};

const Game = ({ userId, onGameEnd }) => {
  const [gameId, setGameId] = useState(null);
  const [targetWord, setTargetWord] = useState('');
  const [isDrawing, setIsDrawing] = useState(false);
  const [timer, setTimer] = useState(ROUND_DURATION);
  const [predictions, setPredictions] = useState([]);
  const [gameStatus, setGameStatus] = useState('idle'); // idle, playing, ended
  const [clearCanvas, setClearCanvas] = useState(false);
  const [drawingData, setDrawingData] = useState(null);
  const [lastPredictionTime, setLastPredictionTime] = useState(0);
  const [availableCategories, setAvailableCategories] = useState(FALLBACK_CATEGORIES);
  const [categoryOrder, setCategoryOrder] = useState(FALLBACK_CATEGORIES);
  const [roundIndex, setRoundIndex] = useState(0);
  const [correctCount, setCorrectCount] = useState(0);
  const [sessionStatus, setSessionStatus] = useState('idle'); // idle, difficulty-select, in-progress, complete
  const [roundSummary, setRoundSummary] = useState(null);
  const [showConfetti, setShowConfetti] = useState(false);
  const [allRoundResults, setAllRoundResults] = useState([]);
  const [showExamples, setShowExamples] = useState(false);
  const [predictionError, setPredictionError] = useState('');
  const [selectedDifficulty, setSelectedDifficulty] = useState(null); // 'easy', 'medium', 'hard'
  const predictionThrottle = 300; // milliseconds

  const roundCompleteRef = useRef(false);
  const timerIntervalRef = useRef(null);

  useEffect(() => {
    const loadCategories = async () => {
      try {
        const categories = await getCategories(null);
        if (Array.isArray(categories) && categories.length > 0) {
          setAvailableCategories(categories);
        } else {
          setAvailableCategories(FALLBACK_CATEGORIES);
        }
      } catch (error) {
        console.error('Error loading categories:', error);
        setAvailableCategories(FALLBACK_CATEGORIES);
      }
    };

    loadCategories();
  }, []);

  const buildCategoryOrder = useCallback((categories) => {
    const uniquePrimary = Array.from(new Set(categories));
    if (uniquePrimary.length >= TOTAL_ROUNDS) {
      return shuffleArray(uniquePrimary).slice(0, TOTAL_ROUNDS);
    }

    // Fallback: complete with default categories if API returns fewer than TOTAL_ROUNDS.
    const merged = [...uniquePrimary, ...FALLBACK_CATEGORIES];
    const uniqueMerged = Array.from(new Set(merged));
    return shuffleArray(uniqueMerged).slice(0, TOTAL_ROUNDS);
  }, []);

  // Helper function to get the top prediction from a list of predictions
  const getTopPrediction = useCallback((preds) => {
    if (!Array.isArray(preds) || preds.length === 0) {
      return { label: null, confidence: 0 };
    }
    return preds.reduce((a, b) => (a.confidence > b.confidence ? a : b));
  }, []);

  const startRound = useCallback(
    async (word, index) => {
      roundCompleteRef.current = false;
      setRoundIndex(index);
      setTargetWord(word);
      setTimer(ROUND_DURATION);
      setPredictions([]);
      setRoundSummary(null);
      setGameStatus('playing');
      setIsDrawing(true);
      setPredictionError('');
      setDrawingData(null);
      setLastPredictionTime(0);
      setGameId(null);
      setClearCanvas(true);
      setTimeout(() => setClearCanvas(false), 60);

      if (userId === null) return;

      try {
        const game = await createGame(userId, word);
        setGameId(game.id);
      } catch (error) {
        console.error('Error starting game:', error);
      }
    },
    [userId]
  );

  const startSession = useCallback((difficulty) => {
    (async () => {
      let categoriesForSession = availableCategories;
      try {
        const categories = await getCategories(difficulty);
        categoriesForSession =
          Array.isArray(categories) && categories.length ? categories : FALLBACK_CATEGORIES;
        setAvailableCategories(categoriesForSession);
      } catch (e) {
        categoriesForSession = FALLBACK_CATEGORIES;
        setAvailableCategories(FALLBACK_CATEGORIES);
      }

      const order = buildCategoryOrder(categoriesForSession);
      if (!order.length) return;

      setCategoryOrder(order);
      setCorrectCount(0);
      setRoundSummary(null);
      setShowConfetti(false);
      setAllRoundResults([]);
      setPredictionError('');
      setSelectedDifficulty(difficulty);
      setSessionStatus('in-progress');
      startRound(order[0], 0);
    })();
  }, [availableCategories, buildCategoryOrder, startRound]);

  const finalizeRound = useCallback(
    async (success, finalPredictions = predictions, finalDrawing = drawingData) => {
      if (roundCompleteRef.current) return;
      roundCompleteRef.current = true;
      setGameStatus('ended');
      setIsDrawing(false);

      const timeTaken = parseFloat((ROUND_DURATION - timer).toFixed(2));
      const roundScore = success ? Math.max(0, 100 - timeTaken * 2) : 0;
      const updatedCorrectCount = success ? correctCount + 1 : correctCount;
      setCorrectCount(updatedCorrectCount);

      if (userId !== null && gameId !== null) {
        try {
          // determine if this is the final round of the session
          const isLastRound =
            roundIndex + 1 >= Math.min(TOTAL_ROUNDS, categoryOrder.length);

          // compute session aggregates if finalizing
          let payload = {
            guessed_correctly: success,
            time_taken: timeTaken,
            predictions: finalPredictions,
            drawing_data: { image: finalDrawing },
            score: parseFloat(roundScore.toFixed(2)),
            difficulty: selectedDifficulty,
          };

          if (isLastRound) {
            const prevTotal = allRoundResults.reduce((s, r) => s + (r.score || 0), 0);
            const sessionTotalScore = parseFloat((prevTotal + roundScore).toFixed(2));

            // total time for the whole session:
            // - use actual recorded time for rounds that were guessed correctly
            // - use full ROUND_DURATION for rounds that were missed or skipped
            const prevTotalTime = allRoundResults.reduce((s, r) => {
              const timeForRound = r.success ? (typeof r.time === 'number' ? r.time : ROUND_DURATION) : ROUND_DURATION;
              return s + timeForRound;
            }, 0);

            const currentRoundTimeForSession = success ? timeTaken : ROUND_DURATION;
            const sessionTotalTime = parseFloat((prevTotalTime + currentRoundTimeForSession).toFixed(2));

            const roundsCount = Math.min(TOTAL_ROUNDS, categoryOrder.length);
            const sessionPerfect = updatedCorrectCount === roundsCount;

            payload = {
              ...payload,
              finalize_session: true,
              session_total_games: 1,
              session_total_score: sessionTotalScore,
              session_best_time: sessionTotalTime,
              session_perfect: sessionPerfect,
            };
          }

          await updateGame(gameId, payload);
        } catch (error) {
          console.error('Error updating game:', error);
        }
      }

      if (onGameEnd) {
        onGameEnd({
          success,
          time: timeTaken,
          score: roundScore,
          word: targetWord,
        });
      }

      setRoundSummary({
        success,
        word: targetWord,
        time: timeTaken,
        score: roundScore,
      });

      // record round result for end-of-session gallery
      try {
        let top_label = null;
        let top_conf = 0;
        if (Array.isArray(finalPredictions) && finalPredictions.length > 0) {
          const top = finalPredictions.reduce((a, b) => (a.confidence > b.confidence ? a : b));
          top_label = top.label;
          top_conf = top.confidence;
        }

        setAllRoundResults((prev) => [
          ...prev,
          {
            word: targetWord,
            image: finalDrawing,
            success,
            predictions: finalPredictions,
            top_prediction: top_label,
            confidence: top_conf,
            score: roundScore,
            time: timeTaken,
          },
        ]);
      } catch (e) {
        console.error('Error recording round result:', e);
      }

      const isLastRound = roundIndex + 1 >= Math.min(TOTAL_ROUNDS, categoryOrder.length);
      if (isLastRound) {
        setSessionStatus('complete');
        setShowConfetti(updatedCorrectCount === Math.min(TOTAL_ROUNDS, categoryOrder.length));
        return;
      }

      setTimeout(() => {
        startRound(categoryOrder[roundIndex + 1], roundIndex + 1);
      }, 1200);
    },
    [
      categoryOrder,
      correctCount,
      drawingData,
      gameId,
      onGameEnd,
      predictions,
      roundIndex,
      startRound,
      targetWord,
      timer,
      userId,
      allRoundResults,
    ]
  );

  useEffect(() => {
    if (gameStatus === 'playing') {
      timerIntervalRef.current = setInterval(() => {
        setTimer((prev) => {
          const next = parseFloat((prev - 0.1).toFixed(2));
          return next < 0 ? 0 : next;
        });
      }, 100);
    }

    return () => {
      if (timerIntervalRef.current) {
        clearInterval(timerIntervalRef.current);
      }
    };
  }, [gameStatus]);

  useEffect(() => {
    if (gameStatus === 'playing' && timer <= 0) {
      // When timer ends, check if the top prediction is the correct word (no confidence threshold required)
      const topPred = getTopPrediction(predictions);
      const isCorrect = topPred.label === targetWord;
      finalizeRound(isCorrect, predictions, drawingData);
    }
  }, [timer, gameStatus, predictions, drawingData, finalizeRound, targetWord, getTopPrediction]);

  const handleDrawingChange = useCallback(
    async (imageData) => {
      if (gameStatus !== 'playing' || sessionStatus !== 'in-progress') return;

      setDrawingData(imageData);

      const now = Date.now();
      if (now - lastPredictionTime < predictionThrottle) {
        return;
      }
      setLastPredictionTime(now);

      try {
        const result = await predictDrawing(imageData, selectedDifficulty);
        setPredictionError('');
        setPredictions(result.predictions);

        if (result.top_prediction === targetWord && result.confidence > SUCCESS_CONFIDENCE_THRESHOLD) {
          finalizeRound(true, result.predictions, imageData);
        }
      } catch (error) {
        console.error('Prediction error:', error);
        const detail =
          error?.response?.data?.detail ||
          error?.message ||
          'Prediction unavailable. Check backend model loading.';
        setPredictionError(detail);
        setPredictions([]);
      }
    },
    [
      finalizeRound,
      gameStatus,
      lastPredictionTime,
      predictionThrottle,
      sessionStatus,
      targetWord,
      selectedDifficulty,
    ]
  );

  const giveUp = useCallback(() => {
    if (gameStatus === 'playing') {
      // When skipping, check if the top prediction is correct AND passes confidence threshold
      const topPred = getTopPrediction(predictions);
      const isCorrect = topPred.label === targetWord && topPred.confidence > SUCCESS_CONFIDENCE_THRESHOLD;
      finalizeRound(isCorrect, predictions, drawingData);
    }
  }, [drawingData, finalizeRound, gameStatus, predictions, targetWord, getTopPrediction]);

  const handleClear = useCallback(() => {
    setPredictions([]);
    setPredictionError('');
    setDrawingData(null);
    setClearCanvas(true);
    setTimeout(() => setClearCanvas(false), 60);
  }, []);

  const openExamples = useCallback(() => {
    if (gameStatus === 'playing') {
      setShowExamples(true);
    }
  }, [gameStatus]);

  const closeExamples = useCallback(() => {
    setShowExamples(false);
  }, []);

  const getExampleImages = (word) => {
    const images = [];

    for (let i = 1; i <= 4; i++) {
      try {
        images.push(
          require(`../resources/${word}-${i}.png`)
        );
      } catch (e) {
        images.push(null);
      }
    }

    return images;
  };

  const currentRoundDisplay =
    sessionStatus === 'in-progress'
      ? roundIndex + 1
      : sessionStatus === 'complete'
      ? TOTAL_ROUNDS
      : 0;
  const displayTimer =
    sessionStatus === 'in-progress'
      ? timer
      : sessionStatus === 'complete'
      ? 0
      : ROUND_DURATION;
  const roundProgress = Math.max(0, Math.min(1, displayTimer / ROUND_DURATION)) * 100;

return (
  <>
    {showExamples && (
      <div className="modal-overlay" onClick={closeExamples}>
        <div
          className="modal-content"
          onClick={(e) => e.stopPropagation()}
        >
          <h3>Examples: {targetWord}</h3>

          <div className="examples-grid">
            {getExampleImages(targetWord).map((img, index) =>
              img ? (
                <img
                  key={index}
                  src={img}
                  alt={`${targetWord}-${index + 1}`}
                  className="example-img"
                />
              ) : (
                <div key={index} className="example-missing">
                  Missing
                </div>
              )
            )}
          </div>

          <button className="btn-secondary" onClick={closeExamples}>
            Close
          </button>
        </div>
      </div>
    )}

    <div className="game-container">
      {showConfetti && <Confetti />}

      <div className="game-header">
        <h2>
          {selectedDifficulty === 'easy' && '🟢'}
          {selectedDifficulty === 'medium' && '🟡'}
          {selectedDifficulty === 'hard' && '🔴'}
          {' '}Drawing Sprint
        </h2>
        <div className="game-info">
          <div className="info-pill">
            Round{' '}
            <strong>
              {currentRoundDisplay}/{TOTAL_ROUNDS}
            </strong>
          </div>
          <div className="info-pill">
            Correct <strong>{correctCount}</strong>
          </div>
          <div className="info-pill timer-pill">
            Time left <strong>{displayTimer.toFixed(1)}s</strong>
            <div className="timer-bar">
              <div className="timer-fill" style={{ width: `${roundProgress}%` }} />
            </div>
          </div>
        </div>
        {sessionStatus === 'in-progress' && (
          <div className="target-word">
            <span>Draw:</span> <strong>{targetWord}</strong>
          </div>
        )}
      </div>

      {sessionStatus === 'idle' && (
        <div className="game-start">
          <h3>Ready for a challenge?</h3>
          <p>You have {ROUND_DURATION} seconds per category. The words appear once each in random order.</p>
          <p>Choose your difficulty level:</p>
          
          <div className="difficulty-buttons">
            <button onClick={() => startSession('easy')} className="btn-primary btn-easy">
              🟢 Easy<br/>
              <span className="difficulty-label">10 Categories</span>
            </button>
            <button onClick={() => startSession('medium')} className="btn-primary btn-medium">
              🟡 Medium<br/>
              <span className="difficulty-label">20 Categories</span>
            </button>
            <button onClick={() => startSession('hard')} className="btn-primary btn-hard">
              🔴 Hard<br/>
              <span className="difficulty-label">30 Categories</span>
            </button>
          </div>
        </div>
      )}

      {sessionStatus === 'in-progress' && (
        <>
          {roundSummary && (
            <div className={`round-summary ${roundSummary.success ? 'success' : 'failure'}`}>
              {roundSummary.success ? (
                <>
                  <strong>Nice! </strong>The AI found "{roundSummary.word}" in{' '}
                  {roundSummary.time.toFixed(1)}s.
                </>
              ) : (
                <>
                  <strong>Time&apos;s up.</strong> The target was "{roundSummary.word}".
                </>
              )}
              <span className="round-summary-sub">Next category loading...</span>
            </div>
          )}

          <div className="game-content">
            <Canvas onDrawingChange={handleDrawingChange} isDrawing={isDrawing} onClear={clearCanvas} />

            <div className="predictions-panel">
              <h3>AI Predictions</h3>
              {predictions.length > 0 ? (
                <ul className="predictions-list">
                  {predictions.map((pred, index) => (
                    <li
                      key={index}
                      className={`prediction-item ${pred.label === targetWord ? 'correct' : ''}`}
                    >
                      <span className="prediction-label">{pred.label}</span>
                      <div className="prediction-bar">
                        <div className="prediction-fill" style={{ width: `${pred.confidence * 100}%` }} />
                      </div>
                      <span className="prediction-confidence">
                        {(pred.confidence * 100).toFixed(1)}%
                      </span>
                    </li>
                  ))}
                </ul>
              ) : predictionError ? (
                <p className="prediction-error">{predictionError}</p>
              ) : (
                <p className="no-predictions">Start drawing to see predictions...</p>
              )}
            </div>
          </div>

          <div className="game-actions">
            <button onClick={giveUp} className="btn-secondary">
              Skip
            </button>
            <button onClick={handleClear} className="btn-secondary">
              Clear
            </button>
            <button onClick={openExamples} className="btn-secondary">
              Examples
            </button>
          </div>
        </>
      )}

      {sessionStatus === 'complete' && (
        <div className="session-summary">
          <h3>All categories done!</h3>
          <p>
            You got {correctCount}/{TOTAL_ROUNDS} right.
            {showConfetti && ' Perfect score!'}
          </p>
          <div className="session-gallery">
            <h4>Round Drawings</h4>
            <div className="gallery-grid">
              {allRoundResults.map((r, i) => (
                <div key={i} className={`gallery-item ${r.success ? 'success' : 'failure'}`}>
                  {r.image ? (
                    <img src={r.image} alt={`round-${i}`} className="gallery-img" />
                  ) : (
                    <div className="no-image">No drawing</div>
                  )}
                  <div className="gallery-meta">
                    <div className="meta-row"><strong>Word:</strong> {r.word}</div>
                    <div className="meta-row">
                      <strong>Status:</strong>{' '}
                      <span className={r.success ? 'meta-success' : 'meta-failure'}>
                        {r.success ? 'Guessed' : 'Missed'}
                      </span>
                    </div>
                    <div className="meta-row">
                      <strong>Top prediction:</strong>{' '}
                      {r.top_prediction ? (
                        <>{r.top_prediction} ({(r.confidence * 100).toFixed(1)}%)</>
                      ) : (
                        '—'
                      )}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <button onClick={() => setSessionStatus('idle')} className="btn-primary">
            Play Again
          </button>
        </div>
      )}
    </div>
    </>
  );
};

export default Game;
