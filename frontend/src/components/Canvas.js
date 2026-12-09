import React, { useRef, useEffect, useState } from 'react';
import '../styles/Canvas.css';

const Canvas = ({ onDrawingChange, isDrawing, onClear }) => {
  const canvasRef = useRef(null);
  const [isMouseDown, setIsMouseDown] = useState(false);
  const [context, setContext] = useState(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = '#000000';
    ctx.lineWidth = 8;  // Traits plus épais pour correspondre au dataset Quick Draw
    setContext(ctx);

    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }, []);

  useEffect(() => {
    if (onClear) {
      clearCanvas();
    }
  }, [onClear]);

  const clearCanvas = () => {
    if (context) {
      const canvas = canvasRef.current;
      context.fillStyle = '#ffffff';
      context.fillRect(0, 0, canvas.width, canvas.height);
    }
  };

  const startDrawing = (e) => {
    if (!isDrawing) return;
    setIsMouseDown(true);
    const { offsetX, offsetY } = e.nativeEvent;
    context.beginPath();
    context.moveTo(offsetX, offsetY);
  };

  const draw = (e) => {
    if (!isMouseDown || !isDrawing) return;
    const { offsetX, offsetY } = e.nativeEvent;
    context.lineTo(offsetX, offsetY);
    context.stroke();

    if (onDrawingChange) {
      const canvas = canvasRef.current;
      const imageData = canvas.toDataURL('image/png');
      onDrawingChange(imageData);
    }
  };

  const stopDrawing = () => {
    setIsMouseDown(false);
    if (context) {
      context.closePath();
    }
  };

  const handleTouchStart = (e) => {
    if (!isDrawing) return;
    e.preventDefault();
    const touch = e.touches[0];
    const rect = canvasRef.current.getBoundingClientRect();
    const x = touch.clientX - rect.left;
    const y = touch.clientY - rect.top;

    setIsMouseDown(true);
    context.beginPath();
    context.moveTo(x, y);
  };

  const handleTouchMove = (e) => {
    if (!isMouseDown || !isDrawing) return;
    e.preventDefault();
    const touch = e.touches[0];
    const rect = canvasRef.current.getBoundingClientRect();
    const x = touch.clientX - rect.left;
    const y = touch.clientY - rect.top;

    context.lineTo(x, y);
    context.stroke();

    if (onDrawingChange) {
      const canvas = canvasRef.current;
      const imageData = canvas.toDataURL('image/png');
      onDrawingChange(imageData);
    }
  };

  const handleTouchEnd = () => {
    stopDrawing();
  };

  return (
    <div className="canvas-container">
      <canvas
        ref={canvasRef}
        width={400}
        height={400}
        className="drawing-canvas"
        onMouseDown={startDrawing}
        onMouseMove={draw}
        onMouseUp={stopDrawing}
        onMouseLeave={stopDrawing}
        onTouchStart={handleTouchStart}
        onTouchMove={handleTouchMove}
        onTouchEnd={handleTouchEnd}
      />
    </div>
  );
};

export default Canvas;
