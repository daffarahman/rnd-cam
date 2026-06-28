import { useEffect, useRef, useState } from 'react';
import { FaceDetector, FilesetResolver, GestureRecognizer } from '@mediapipe/tasks-vision';

function App() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const recognizerRef = useRef<GestureRecognizer | null>(null);
  const detectorRef = useRef<FaceDetector | null>(null);
  
  const [isLoaded, setIsLoaded] = useState(false);
  const [isBlurred, setIsBlurred] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Keep track of peace signs and total detected people (faces)
  const [peaceCount, setPeaceCount] = useState(0);
  const [totalCount, setTotalCount] = useState(0);

  // Debug toggle state
  const [showDebug, setShowDebug] = useState(true);
  const showDebugRef = useRef(showDebug);

  useEffect(() => {
    showDebugRef.current = showDebug;
  }, [showDebug]);

  useEffect(() => {
    let active = true;
    let stream: MediaStream | null = null;
    let animationFrameId: number;

    async function initCameraAndAI() {
      try {
        // 1. Get user media (webcam)
        stream = await navigator.mediaDevices.getUserMedia({
          video: {
            width: { ideal: 1280 },
            height: { ideal: 720 },
            facingMode: 'user'
          },
          audio: false
        });

        if (!active) return;

        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.onloadedmetadata = () => {
            videoRef.current?.play().catch(e => {
              console.error("Error playing video:", e);
            });
          };
        }

        // 2. Initialize MediaPipe using local files
        const vision = await FilesetResolver.forVisionTasks(
          window.location.origin + "/wasm"
        );
        
        // 2a. Gesture Recognizer
        const recognizer = await GestureRecognizer.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: "/gesture_recognizer.task",
            delegate: "GPU"
          },
          runningMode: "VIDEO",
          numHands: 6 // Support up to 3 people showing both hands
        });

        // 2b. Face Detector
        const detector = await FaceDetector.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: "/blaze_face_short_range.tflite",
            delegate: "GPU"
          },
          runningMode: "VIDEO"
        });

        if (!active) {
          recognizer.close();
          detector.close();
          return;
        }

        recognizerRef.current = recognizer;
        detectorRef.current = detector;
        setIsLoaded(true);

        // Helper to normalize face coordinates
        const getNormalizedFace = (det: any, videoWidth: number, videoHeight: number) => {
          const box = det.boundingBox;
          if (!box) return null;
          
          let ox = box.originX !== undefined ? box.originX : box.origin_x;
          let oy = box.originY !== undefined ? box.originY : box.origin_y;
          let w = box.width;
          let h = box.height;

          // Normalize if values are in pixels
          if (ox > 1.0 || w > 1.0) {
            ox = ox / videoWidth;
            oy = oy / videoHeight;
            w = w / videoWidth;
            h = h / videoHeight;
          }

          return { ox, oy, w, h };
        };

        // 3. Prediction loop
        let lastVideoTime = -1;
        
        const predict = () => {
          if (!active) return;

          const video = videoRef.current;
          const recognizer = recognizerRef.current;
          const detector = detectorRef.current;
          const canvas = canvasRef.current;
          const ctx = canvas?.getContext('2d');

          if (video && recognizer && detector && video.readyState >= 2) {
            const currentTime = video.currentTime;
            if (currentTime !== lastVideoTime) {
              lastVideoTime = currentTime;
              
              const nowInMs = performance.now();
              const resultsHands = recognizer.recognizeForVideo(video, nowInMs);
              const resultsFaces = detector.detectForVideo(video, nowInMs);

              let shouldBlur = false;
              let peacePeopleCount = 0;
              let totalPeopleCount = 0;

              const detectedHands: { handedness: 'Left' | 'Right'; x: number; y: number; isPeace: boolean }[] = [];
              const detectedFaces: { cx: number; cy: number; width: number; height: number }[] = [];

              // Map detected hands
              if (resultsHands.gestures && resultsHands.gestures.length > 0) {
                for (let i = 0; i < resultsHands.gestures.length; i++) {
                  const gestureList = resultsHands.gestures[i];
                  const handednessList = resultsHands.handedness[i];

                  if (gestureList.length > 0 && handednessList.length > 0) {
                    const topGesture = gestureList[0];
                    const topHandedness = handednessList[0];

                    const isPeace = topGesture.categoryName === 'Victory' && topGesture.score > 0.5;

                    // Calculate centroid of landmarks
                    const landmarks = resultsHands.landmarks[i];
                    let sumX = 0;
                    let sumY = 0;
                    landmarks.forEach(pt => {
                      sumX += pt.x;
                      sumY += pt.y;
                    });
                    const cx = sumX / landmarks.length;
                    const cy = sumY / landmarks.length;

                    detectedHands.push({
                      handedness: topHandedness.categoryName as 'Left' | 'Right',
                      x: cx,
                      y: cy,
                      isPeace
                    });
                  }
                }
              }

              // Map detected faces
              if (resultsFaces.detections && resultsFaces.detections.length > 0) {
                resultsFaces.detections.forEach(det => {
                  const score = det.categories?.[0]?.score ?? 1.0;
                  if (score < 0.45) return;

                  const norm = getNormalizedFace(det, video.videoWidth, video.videoHeight);
                  if (norm) {
                    const cx = norm.ox + norm.w / 2;
                    const cy = norm.oy + norm.h / 2;
                    detectedFaces.push({
                      cx,
                      cy,
                      width: norm.w,
                      height: norm.h
                    });
                  }
                });
              }

              // Associate each hand to its closest face (within range threshold of 0.45)
              const maxDistance = 0.45;
              const handsWithFaceIdx = detectedHands.map(hand => {
                let closestFaceIdx = -1;
                let minD = Infinity;

                for (let i = 0; i < detectedFaces.length; i++) {
                  const face = detectedFaces[i];
                  const dx = hand.x - face.cx;
                  const dy = hand.y - face.cy;
                  const dist = Math.sqrt(dx * dx + dy * dy);

                  if (dist < minD && dist < maxDistance) {
                    minD = dist;
                    closestFaceIdx = i;
                  }
                }

                return {
                  ...hand,
                  closestFaceIdx
                };
              });

              // Process statistics per face
              totalPeopleCount = detectedFaces.length;
              if (totalPeopleCount > 0) {
                let peaceCountLocal = 0;
                for (let i = 0; i < totalPeopleCount; i++) {
                  const faceHands = handsWithFaceIdx.filter(h => h.closestFaceIdx === i);
                  // Person must have at least one hand showing the peace sign
                  const isPeacePerson = faceHands.some(h => h.isPeace);
                  if (isPeacePerson) {
                    peaceCountLocal++;
                  }
                }
                peacePeopleCount = peaceCountLocal;
                shouldBlur = peacePeopleCount === totalPeopleCount;
              }

              setIsBlurred(shouldBlur);
              setPeaceCount(prev => prev !== peacePeopleCount ? peacePeopleCount : prev);
              setTotalCount(prev => prev !== totalPeopleCount ? totalPeopleCount : prev);

              // 4. Render debug visualizer to Canvas
              if (canvas && ctx) {
                canvas.width = video.clientWidth;
                canvas.height = video.clientHeight;
                ctx.clearRect(0, 0, canvas.width, canvas.height);

                if (showDebugRef.current) {
                  // Draw Face circles (Purple outline)
                  detectedFaces.forEach(face => {
                    const cx = face.cx * canvas.width;
                    const cy = face.cy * canvas.height;
                    const r = Math.max(face.width * canvas.width, face.height * canvas.height) / 1.7;

                    ctx.beginPath();
                    ctx.arc(cx, cy, r, 0, 2 * Math.PI);
                    ctx.strokeStyle = 'rgba(170, 59, 255, 0.85)';
                    ctx.lineWidth = 4;
                    ctx.stroke();
                  });

                  // Draw Hand circles (Green if peace, Red if not)
                  detectedHands.forEach(hand => {
                    const hx = hand.x * canvas.width;
                    const hy = hand.y * canvas.height;

                    ctx.beginPath();
                    ctx.arc(hx, hy, 18, 0, 2 * Math.PI);
                    ctx.fillStyle = hand.isPeace ? 'rgba(74, 255, 128, 0.85)' : 'rgba(255, 74, 74, 0.85)';
                    ctx.fill();
                    ctx.strokeStyle = '#ffffff';
                    ctx.lineWidth = 3;
                    ctx.stroke();
                  });
                }
              }
            }
          }

          animationFrameId = requestAnimationFrame(predict);
        };

        predict();

      } catch (err: any) {
        console.error("Initialization error:", err);
        if (!active) return;
        setError(err?.message || "Failed to initialize camera or gesture recognition model.");
      }
    }

    initCameraAndAI();

    return () => {
      active = false;
      cancelAnimationFrame(animationFrameId);
      if (stream) {
        stream.getTracks().forEach(track => track.stop());
      }
      if (recognizerRef.current) {
        recognizerRef.current.close();
      }
      if (detectorRef.current) {
        detectorRef.current.close();
      }
    };
  }, []);

  const isAllPeace = totalCount > 0 && peaceCount === totalCount;

  return (
    <div className="video-container">
      {/* Display error message if initialization fails */}
      {error && (
        <div style={{
          position: 'absolute',
          top: 0,
          left: 0,
          width: '100%',
          height: '100%',
          display: 'flex',
          justifyContent: 'center',
          alignItems: 'center',
          background: '#0d0c10',
          color: '#ff4a4a',
          fontSize: '18px',
          zIndex: 20,
          textAlign: 'center',
          padding: '20px',
          boxSizing: 'border-box'
        }}>
          <div>
            <h3 style={{ margin: '0 0 10px' }}>Error</h3>
            <p>{error}</p>
          </div>
        </div>
      )}

      {/* Modern loading indicator overlay */}
      {!isLoaded && !error && (
        <div className="loader-container">
          <div className="spinner"></div>
          <div className="loader-text">Loading Camera & AI...</div>
        </div>
      )}

      {/* Ratio Indicator Overlay (Top Left) */}
      {isLoaded && !error && (
        <div className={`ratio-indicator ${isAllPeace ? 'all-peace' : ''}`}>
          <span className="icon">✌️</span>
          <span className="numbers">{peaceCount} / {totalCount}</span>
        </div>
      )}

      {/* Floating Debug Toggle (Top Right) */}
      {isLoaded && !error && (
        <button 
          className={`debug-toggle ${showDebug ? 'active' : ''}`}
          onClick={() => setShowDebug(!showDebug)}
        >
          {showDebug ? 'Hide Debug' : 'Show Debug'}
        </button>
      )}

      {/* Debug canvas overlay */}
      {isLoaded && !error && (
        <canvas ref={canvasRef} />
      )}

      {/* Main video feed */}
      <video
        ref={videoRef}
        playsInline
        muted
        className={isBlurred ? 'blurred' : ''}
      />
    </div>
  );
}

export default App;
