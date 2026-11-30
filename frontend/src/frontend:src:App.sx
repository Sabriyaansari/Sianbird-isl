import React, { useEffect, useRef, useState } from "react";
import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";
import {
  DEMO_SIGNS,
  PUBLIC_SERVICE_CATEGORIES,
  classifyHandLandmarksLocal,
} from "./data/islDictionary";
import { normalizeSpeechLocal } from "./utils/tanglishProcessor";

const API_BASE = import.meta.env.VITE_API_URL || "";

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

export default function App() {
  // Session & settings
  const [sessionActive, setSessionActive] = useState(false);
  const [outputLang, setOutputLang] = useState("en"); // "en" | "ta"
  const [speechLang, setSpeechLang] = useState("en-IN"); // "en-IN" | "ta-IN"
  const [backendOnline, setBackendOnline] = useState(false);

  // Status & feedback
  const [statusBanner, setStatusBanner] = useState(
    'Press "START COMMUNICATION" to begin.'
  );
  const [signError, setSignError] = useState("");
  const [speechError, setSpeechError] = useState("");
  const [pendingConfirm, setPendingConfirm] = useState(null);

  // Live telemetry
  const [modelReady, setModelReady] = useState(false);
  const [modelLoading, setModelLoading] = useState(false);
  const [liveSignGuess, setLiveSignGuess] = useState(null);
  const [holdProgress, setHoldProgress] = useState(0);
  const [micActive, setMicActive] = useState(false);
  const [micLevel, setMicLevel] = useState(0);
  const [isSpeakingTTS, setIsSpeakingTTS] = useState(false);

  // Conversation & UI helpers
  const [messages, setMessages] = useState([]);
  const [activeServiceTab, setActiveServiceTab] = useState("hospital");
  const [editingId, setEditingId] = useState(null);
  const [editDraft, setEditDraft] = useState("");
  const [tanglishTestInput, setTanglishTestInput] = useState("");

  // Refs for real-time loops without stale closures
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const handLandmarkerRef = useRef(null);
  const rafRef = useRef(null);
  const sessionActiveRef = useRef(false);
  const outputLangRef = useRef(outputLang);
  const speechLangRef = useRef(speechLang);
  const recognitionRef = useRef(null);
  const audioCtxRef = useRef(null);
  const micRafRef = useRef(null);
  const isSpeakingTTSRef = useRef(false);

  const holdStateRef = useRef({
    signId: null,
    startTime: 0,
    lastCommittedId: null,
    lastCommittedAt: 0,
    unrecognisedStart: 0,
  });

  useEffect(() => {
    outputLangRef.current = outputLang;
  }, [outputLang]);

  useEffect(() => {
    speechLangRef.current = speechLang;
  }, [speechLang]);

  useEffect(() => {
    // Check optional FastAPI backend availability
    fetch(`${API_BASE}/api/health`)
      .then((res) => res.ok && setBackendOnline(true))
      .catch(() => setBackendOnline(false));

    return () => {
      stopEverything();
    };
  }, []);

  // -------------------------------------------------------------------------
  // Text-to-Speech (pauses mic briefly to prevent echo feedback)
  // -------------------------------------------------------------------------
  function speakText(text, langCode = outputLangRef.current) {
    if (!("speechSynthesis" in window) || !text) return;
    window.speechSynthesis.cancel();

    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = langCode === "ta" ? "ta-IN" : "en-IN";
    utterance.rate = 0.95;

    utterance.onstart = () => {
      isSpeakingTTSRef.current = true;
      setIsSpeakingTTS(true);
      if (recognitionRef.current) {
        try {
          recognitionRef.current.abort();
        } catch {}
      }
    };

    utterance.onend = () => {
      isSpeakingTTSRef.current = false;
      setIsSpeakingTTS(false);
      if (sessionActiveRef.current) {
        setTimeout(() => startSpeechRecognition(true), 350);
      }
    };

    utterance.onerror = () => {
      isSpeakingTTSRef.current = false;
      setIsSpeakingTTS(false);
    };

    window.speechSynthesis.speak(utterance);
  }

  // -------------------------------------------------------------------------
  // Conversation Message Helper
  // -------------------------------------------------------------------------
  function addMessage({ sender, en, ta, rawInput = "", confidence = null, style = "", source = "live" }) {
    const msg = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      sender, // "deaf" | "hearing"
      en,
      ta,
      rawInput,
      confidence,
      style,
      source,
      timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    };

    setMessages((prev) => [...prev, msg]);

    // Speak aloud when Deaf user signs or triggers a Quick Card
    if (sender === "deaf") {
      const spoken = outputLangRef.current === "ta" ? ta : en;
      speakText(spoken, outputLangRef.current);
    }
  }

  // -------------------------------------------------------------------------
  // MediaPipe HandLandmarker Initialization
  // -------------------------------------------------------------------------
  async function initHandLandmarker() {
    if (handLandmarkerRef.current) return handLandmarkerRef.current;
    setModelLoading(true);
    try {
      const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
      );
      const landmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
          delegate: "GPU",
        },
        runningMode: "VIDEO",
        numHands: 2,
      });
      handLandmarkerRef.current = landmarker;
      setModelReady(true);
      return landmarker;
    } catch (err) {
      console.error("MediaPipe init error:", err);
      setSignError("Hand-tracking model failed to load. You can still use Demo Sign buttons & Quick Cards.");
      return null;
    } finally {
      setModelLoading(false);
    }
  }

  // -------------------------------------------------------------------------
  // Start / End One-Press Session
  // -------------------------------------------------------------------------
  async function handleStartCommunication() {
    setSignError("");
    setSpeechError("");
    setPendingConfirm(null);

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
        audio: {
          noiseSuppression: true,
          echoCancellation: true,
          autoGainControl: true,
        },
      });

      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }

      sessionActiveRef.current = true;
      setSessionActive(true);
      setStatusBanner("Communication started. You can sign or speak now.");

      setupAudioMeter(stream);
      await initHandLandmarker();
      runVisionLoop();
      startSpeechRecognition(true);
    } catch (err) {
      console.error(err);
      setStatusBanner(
        "Camera or microphone permission denied. Please allow permissions or use Quick Cards / Demo Mode below."
      );
    }
  }

  function stopEverything() {
    sessionActiveRef.current = false;
    setSessionActive(false);
    setMicActive(false);
    setMicLevel(0);
    setHoldProgress(0);
    setLiveSignGuess(null);
    setPendingConfirm(null);

    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    if (micRafRef.current) cancelAnimationFrame(micRafRef.current);

    if (recognitionRef.current) {
      try {
        recognitionRef.current.abort();
      } catch {}
      recognitionRef.current = null;
    }

    if (audioCtxRef.current) {
      audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }

    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
  }

  function handleEndAndClear() {
    stopEverything();
    setMessages([]);
    setSignError("");
    setSpeechError("");
    setStatusBanner('Session ended. Press "START COMMUNICATION" when ready.');
  }

  // -------------------------------------------------------------------------
  // Real-Time Webcam Sign Detection Loop
  // -------------------------------------------------------------------------
  function drawLandmarks(ctx, landmarks, width, height) {
    ctx.strokeStyle = "#22c55e";
    ctx.lineWidth = 3;
    for (const [start, end] of HAND_CONNECTIONS) {
      const a = landmarks[start];
      const b = landmarks[end];
      ctx.beginPath();
      ctx.moveTo(a.x * width, a.y * height);
      ctx.lineTo(b.x * width, b.y * height);
      ctx.stroke();
    }
    ctx.fillStyle = "#facc15";
    for (const pt of landmarks) {
      ctx.beginPath();
      ctx.arc(pt.x * width, pt.y * height, 5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function runVisionLoop() {
    const loop = () => {
      if (!sessionActiveRef.current) return;

      const video = videoRef.current;
      const canvas = canvasRef.current;
      const landmarker = handLandmarkerRef.current;

      if (video && canvas && video.readyState >= 2) {
        if (canvas.width !== video.videoWidth) {
          canvas.width = video.videoWidth;
          canvas.height = video.videoHeight;
        }

        const ctx = canvas.getContext("2d");
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        if (landmarker) {
          const result = landmarker.detectForVideo(video, performance.now());
          if (result.landmarks && result.landmarks.length > 0) {
            const hand = result.landmarks[0];
            drawLandmarks(ctx, hand, canvas.width, canvas.height);

            const pred = classifyHandLandmarksLocal(hand);
            const now = Date.now();
            const hold = holdStateRef.current;

            if (pred.recognised) {
              setSignError("");
              hold.unrecognisedStart = 0;
              setLiveSignGuess(pred);

              if (hold.signId === pred.signId) {
                const elapsed = now - hold.startTime;
                const pct = Math.min(100, Math.round((elapsed / 950) * 100));
                setHoldProgress(pct);

                const cooldownPassed =
                  hold.lastCommittedId !== pred.signId || now - hold.lastCommittedAt > 3000;

                if (elapsed >= 950 && cooldownPassed) {
                  hold.lastCommittedId = pred.signId;
                  hold.lastCommittedAt = now;
                  hold.startTime = now;
                  setHoldProgress(0);

                  if (pred.requiresConfirmation) {
                    setPendingConfirm(pred);
                  } else {
                    addMessage({
                      sender: "deaf",
                      en: pred.textEn,
                      ta: pred.textTa,
                      confidence: pred.confidence,
                      source: "ISL Camera (Demo Model)",
                    });
                  }
                }
              } else {
                hold.signId = pred.signId;
                hold.startTime = now;
                setHoldProgress(10);
              }
            } else {
              setLiveSignGuess({ recognised: false, confidence: pred.confidence });
              setHoldProgress(0);
              hold.signId = null;

              if (!hold.unrecognisedStart) hold.unrecognisedStart = now;
              if (now - hold.unrecognisedStart > 1600) {
                setSignError("Sign not recognised. Please show the sign again.");
              }
            }
          } else {
            setLiveSignGuess(null);
            setHoldProgress(0);
            holdStateRef.current.signId = null;
            holdStateRef.current.unrecognisedStart = 0;
          }
        }
      }

      rafRef.current = requestAnimationFrame(loop);
    };

    rafRef.current = requestAnimationFrame(loop);
  }

  // -------------------------------------------------------------------------
  // Audio Meter (Voice Activity Detection Visual)
  // -------------------------------------------------------------------------
  function setupAudioMeter(stream) {
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const ctx = new AudioCtx();
      audioCtxRef.current = ctx;
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      source.connect(analyser);

      const data = new Uint8Array(analyser.frequencyBinCount);
      const tick = () => {
        if (!sessionActiveRef.current) return;
        analyser.getByteFrequencyData(data);
        const avg = data.reduce((sum, v) => sum + v, 0) / data.length;
        setMicLevel(Math.min(100, Math.round(avg * 1.8)));
        micRafRef.current = requestAnimationFrame(tick);
      };
      tick();
    } catch {
      // Ignore if AudioContext unavailable
    }
  }

  // -------------------------------------------------------------------------
  // Speech-to-Text (Tamil / English / Tanglish)
  // -------------------------------------------------------------------------
  function startSpeechRecognition(autoRestart = false) {
    if (!sessionActiveRef.current || isSpeakingTTSRef.current) return;

    const SpeechRecognition =
      window.SpeechRecognition || window.webkitSpeechRecognition;

    if (!SpeechRecognition) {
      setSpeechError(
        "Speech recognition is not supported in this browser (use Chrome or Edge). You can test spoken input below."
      );
      return;
    }

    if (recognitionRef.current) {
      try {
        recognitionRef.current.abort();
      } catch {}
    }

    const recognition = new SpeechRecognition();
    recognition.lang = speechLangRef.current;
    recognition.continuous = false;
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;

    recognition.onstart = () => {
      setMicActive(true);
      setSpeechError("");
    };

    recognition.onresult = async (event) => {
      const result = event.results[0][0];
      const transcript = result.transcript;
      const confidence = result.confidence || 0.85;
      await processSpokenTranscript(transcript, confidence);
    };

    recognition.onerror = (event) => {
      if (event.error === "no-speech" || event.error === "aborted") {
        // Quiet background — restart smoothly if session active
        return;
      }
      if (event.error === "not-allowed") {
        setSpeechError("Microphone permission blocked.");
        return;
      }
      setSpeechError("We couldn't hear that clearly. Please speak again.");
    };

    recognition.onend = () => {
      setMicActive(false);
      if (autoRestart && sessionActiveRef.current && !isSpeakingTTSRef.current) {
        setTimeout(() => startSpeechRecognition(true), 400);
      }
    };

    recognitionRef.current = recognition;
    try {
      recognition.start();
    } catch {
      // Ignore rapid restart error
    }
  }

  async function processSpokenTranscript(transcript, confidence = 0.85) {
    let normalized = null;

    if (backendOnline) {
      try {
        const res = await fetch(`${API_BASE}/api/normalize-speech`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            transcript,
            confidence,
            speech_lang: speechLangRef.current,
            target_output_lang: outputLangRef.current,
          }),
        });
        const data = await res.json();
        normalized = {
          understood: data.understood,
          rawTranscript: data.raw_transcript,
          detectedStyle: data.detected_style,
          textEn: data.text_en,
          textTa: data.text_ta,
          confidence: data.confidence,
          message: data.message,
        };
      } catch {
        normalized = normalizeSpeechLocal(transcript, confidence);
      }
    } else {
      normalized = normalizeSpeechLocal(transcript, confidence);
    }

    if (!normalized.understood) {
      setSpeechError(
        normalized.message || "We couldn't hear that clearly. Please speak again."
      );
      return;
    }

    setSpeechError("");
    addMessage({
      sender: "hearing",
      en: normalized.textEn,
      ta: normalized.textTa,
      rawInput: normalized.rawTranscript,
      confidence: normalized.confidence,
      style: normalized.detectedStyle,
      source: "Microphone Speech",
    });
  }

  // -------------------------------------------------------------------------
  // Message Editing & Demo Actions
  // -------------------------------------------------------------------------
  function startEdit(msg) {
    setEditingId(msg.id);
    setEditDraft(outputLang === "ta" ? msg.ta : msg.en);
  }

  function saveEdit(msgId) {
    setMessages((prev) =>
      prev.map((m) =>
        m.id === msgId
          ? {
              ...m,
              en: outputLang === "en" ? editDraft : m.en,
              ta: outputLang === "ta" ? editDraft : m.ta,
              edited: true,
            }
          : m
      )
    );
    setEditingId(null);
    setEditDraft("");
  }

  function triggerDemoSign(sign) {
    setSignError("");
    addMessage({
      sender: "deaf",
      en: sign.en,
      ta: sign.ta,
      confidence: 0.95,
      source: "Demo Sign Trigger",
    });
  }

  const latestMessage = messages[messages.length - 1];

  return (
    <div className="app-shell">
      {/* Top Accessible Header */}
      <header className="top-bar">
        <div>
          <h1>SignBridge – ISL Translator</h1>
          <p className="subtitle">
            One-Press Communication for Public Services (Tamil Nadu Prototype)
          </p>
        </div>

        <div className="header-controls">
          <div className="lang-toggle" role="group" aria-label="Output Language">
            <span className="control-label">Output Language:</span>
            <button
              className={`pill-btn ${outputLang === "en" ? "active" : ""}`}
              onClick={() => setOutputLang("en")}
            >
              English
            </button>
            <button
              className={`pill-btn ${outputLang === "ta" ? "active" : ""}`}
              onClick={() => setOutputLang("ta")}
            >
              தமிழ் (Tamil)
            </button>
          </div>

          <div className="lang-toggle" role="group" aria-label="Staff Speech Language">
            <span className="control-label">Speaker Mic:</span>
            <button
              className={`pill-btn ${speechLang === "en-IN" ? "active" : ""}`}
              onClick={() => setSpeechLang("en-IN")}
            >
              EN-IN
            </button>
            <button
              className={`pill-btn ${speechLang === "ta-IN" ? "active" : ""}`}
              onClick={() => setSpeechLang("ta-IN")}
            >
              தமிழ்
            </button>
          </div>

          <span className={`status-chip ${backendOnline ? "online" : "local"}`}>
            {backendOnline ? "FastAPI Connected" : "Browser Offline Mode"}
          </span>
        </div>
      </header>

      {/* Honest Prototype Notice */}
      <div className="demo-disclaimer">
        <strong>Prototype Demo Mode:</strong> Live hand tracking and speech recognition are active.
        Sign-to-text currently supports a <strong>limited 6-sign demo vocabulary</strong> (not full ISL).
        Use the Quick Service Cards below anytime as a reliable backup.
      </div>

      {/* Primary One-Press Action Bar */}
      <section className="action-hero">
        {!sessionActive ? (
          <button className="btn-start-huge" onClick={handleStartCommunication}>
            ▶ START COMMUNICATION
          </button>
        ) : (
          <div className="active-controls-row">
            <button
              className="btn-speak-manual"
              onClick={() => startSpeechRecognition(true)}
              disabled={isSpeakingTTS}
            >
              🎤 {micActive ? "Listening for Reply..." : "Tap to Speak Reply"}
            </button>
            <button className="btn-end-clear" onClick={handleEndAndClear}>
              ✕ CLEAR / END SESSION
            </button>
          </div>
        )}

        <p className="status-banner" aria-live="polite">
          {statusBanner}
        </p>
      </section>

      {/* Large Caption Display for Quick Reading Across the Counter */}
      {latestMessage && (
        <section
          className={`spotlight-caption ${
            latestMessage.sender === "deaf" ? "from-deaf" : "from-hearing"
          }`}
          aria-live="polite"
        >
          <div className="spotlight-meta">
            <span>
              {latestMessage.sender === "deaf"
                ? "🤟 Deaf User (Translated ISL)"
                : "🗣️ Staff / Hearing User (Spoken Reply)"}
            </span>
            <button
              className="btn-replay-lg"
              onClick={() =>
                speakText(
                  outputLang === "ta" ? latestMessage.ta : latestMessage.en,
                  outputLang
                )
              }
            >
              🔊 Replay Audio
            </button>
          </div>
          <div className="spotlight-text">
            {outputLang === "ta" ? latestMessage.ta : latestMessage.en}
          </div>
          <div className="spotlight-subtext">
            {outputLang === "ta" ? latestMessage.en : latestMessage.ta}
          </div>
        </section>
      )}

      {/* Main Two-Column Communication Workspace */}
      <main className="workspace-grid">
        {/* LEFT: Camera & Speech Capture Panel */}
        <section className="panel camera-panel">
          <div className="panel-header">
            <h2>1. Live Camera (ISL Sign Input)</h2>
            {modelLoading && <span className="badge">Loading ML Hand Tracker...</span>}
            {modelReady && !modelLoading && <span className="badge ok">Hand Tracker Ready</span>}
          </div>

          <div className="video-stage">
            <video ref={videoRef} playsInline muted className="webcam-video" />
            <canvas ref={canvasRef} className="landmark-canvas" />

            {!sessionActive && (
              <div className="video-placeholder">
                Press <strong>START COMMUNICATION</strong> to turn on camera & microphone
              </div>
            )}

            {sessionActive && liveSignGuess && (
              <div className="hud-overlay">
                {liveSignGuess.recognised ? (
                  <>
                    <div className="hud-title">
                      Detected: <strong>{liveSignGuess.textEn}</strong> (
                      {Math.round(liveSignGuess.confidence * 100)}% confidence)
                    </div>
                    <div className="hold-bar-bg">
                      <div className="hold-bar-fill" style={{ width: `${holdProgress}%` }} />
                    </div>
                    <small>Hold gesture steady to send...</small>
                  </>
                ) : (
                  <div className="hud-title warn">
                    Unclear sign ({Math.round(liveSignGuess.confidence * 100)}%)
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Low-confidence confirmation prompt */}
          {pendingConfirm && (
            <div className="alert-box confirm">
              <span>
                Confirm sign: <strong>"{pendingConfirm.textEn}"</strong> (
                {Math.round(pendingConfirm.confidence * 100)}%)?
              </span>
              <div className="alert-actions">
                <button
                  className="btn-sm ok"
                  onClick={() => {
                    addMessage({
                      sender: "deaf",
                      en: pendingConfirm.textEn,
                      ta: pendingConfirm.textTa,
                      confidence: pendingConfirm.confidence,
                      source: "Confirmed ISL Sign",
                    });
                    setPendingConfirm(null);
                  }}
                >
                  ✓ Yes, Send
                </button>
                <button className="btn-sm" onClick={() => setPendingConfirm(null)}>
                  Retry
                </button>
              </div>
            </div>
          )}

          {signError && (
            <div className="alert-box error">
              <span>⚠️ {signError}</span>
              <button className="btn-sm" onClick={() => setSignError("")}>
                Dismiss
              </button>
            </div>
          )}

          {/* Mic & Noise Status */}
          <div className="mic-card">
            <div className="mic-row">
              <span>
                <strong>2. Staff Microphone:</strong>{" "}
                {isSpeakingTTS
                  ? "Paused while speaking audio..."
                  : micActive
                  ? `Listening (${speechLang === "ta-IN" ? "Tamil" : "English"})`
                  : "Standby"}
              </span>
              <span className="noise-badge">Noise Suppression ON</span>
            </div>
            <div className="mic-meter-bg" aria-label="Microphone volume level">
              <div className="mic-meter-fill" style={{ width: `${micLevel}%` }} />
            </div>

            {speechError && (
              <div className="alert-box error">
                <span>⚠️ {speechError}</span>
                <button className="btn-sm" onClick={() => startSpeechRecognition(true)}>
                  🔁 Repeat
                </button>
              </div>
            )}

            {/* Tanglish / Spoken Simulator for Testing Without Mic */}
            <form
              className="tanglish-test-form"
              onSubmit={(e) => {
                e.preventDefault();
                if (!tanglishTestInput.trim()) return;
                processSpokenTranscript(tanglishTestInput, 0.9);
                setTanglishTestInput("");
              }}
            >
              <input
                type="text"
                placeholder='Test Tanglish speech (e.g. "Doctor, enakku pain irukku")'
                value={tanglishTestInput}
                onChange={(e) => setTanglishTestInput(e.target.value)}
              />
              <button type="submit" className="btn-sm ok">
                Test Reply
              </button>
            </form>
          </div>

          {/* Demo Sign Gesture Guide & Clickable Triggers */}
          <div className="demo-signs-box">
            <h3>Demo Sign Guide (6 Sample Gestures)</h3>
            <div className="demo-signs-grid">
              {Object.values(DEMO_SIGNS).map((s) => (
                <button
                  key={s.id}
                  className="demo-sign-btn"
                  onClick={() => triggerDemoSign(s)}
                  title="Click to simulate this ISL sign"
                >
                  <span className="gesture-name">{s.gestureGuide}</span>
                  <span className="gesture-meaning">
                    {outputLang === "ta" ? s.ta : s.en}
                  </span>
                </button>
              ))}
            </div>
          </div>
        </section>

        {/* RIGHT: Two-Way Conversation Log + Public Service Quick Cards */}
        <section className="panel conversation-panel">
          <div className="panel-header">
            <h2>Two-Way Conversation</h2>
            <span className="badge">{messages.length} messages</span>
          </div>

          <div className="chat-log">
            {messages.length === 0 ? (
              <div className="empty-chat">
                <p>No messages yet.</p>
                <p>
                  Show a sign to the camera, speak into the microphone, or tap a{" "}
                  <strong>Quick Service Card</strong> below.
                </p>
              </div>
            ) : (
              messages.map((msg) => (
                <div
                  key={msg.id}
                  className={`chat-bubble ${
                    msg.sender === "deaf" ? "bubble-deaf" : "bubble-hearing"
                  }`}
                >
                  <div className="bubble-header">
                    <strong>
                      {msg.sender === "deaf"
                        ? "🤟 Deaf User (ISL)"
                        : "🗣️ Staff / Hearing User"}
                    </strong>
                    <span className="bubble-meta">
                      {msg.timestamp}
                      {msg.style ? ` • ${msg.style}` : ""}
                      {msg.confidence ? ` • ${Math.round(msg.confidence * 100)}%` : ""}
                      {msg.edited ? " • Edited" : ""}
                    </span>
                  </div>

                  {editingId === msg.id ? (
                    <div className="edit-row">
                      <input
                        type="text"
                        value={editDraft}
                        onChange={(e) => setEditDraft(e.target.value)}
                      />
                      <button className="btn-sm ok" onClick={() => saveEdit(msg.id)}>
                        Save
                      </button>
                      <button className="btn-sm" onClick={() => setEditingId(null)}>
                        Cancel
                      </button>
                    </div>
                  ) : (
                    <>
                      <p className="bubble-primary">
                        {outputLang === "ta" ? msg.ta : msg.en}
                      </p>
                      <p className="bubble-secondary">
                        {outputLang === "ta" ? msg.en : msg.ta}
                      </p>
                      {msg.rawInput && msg.rawInput !== msg.en && msg.rawInput !== msg.ta && (
                        <p className="bubble-raw">Heard: "{msg.rawInput}"</p>
                      )}
                    </>
                  )}

                  <div className="bubble-actions">
                    <button
                      className="btn-mini"
                      onClick={() =>
                        speakText(outputLang === "ta" ? msg.ta : msg.en, outputLang)
                      }
                    >
                      🔊 Replay Audio
                    </button>
                    <button className="btn-mini" onClick={() => startEdit(msg)}>
                      ✏️ Correct Text
                    </button>
                  </div>
                </div>
              ))
            )}
          </div>

          {/* Emergency & Public Service Quick Mode */}
          <div className="service-mode-box">
            <h3>Emergency & Public Service Quick Cards (One-Tap Backup)</h3>
            <div className="service-tabs">
              {Object.values(PUBLIC_SERVICE_CATEGORIES).map((cat) => (
                <button
                  key={cat.id}
                  className={`tab-btn ${activeServiceTab === cat.id ? "active" : ""}`}
                  onClick={() => setActiveServiceTab(cat.id)}
                >
                  {cat.icon} {outputLang === "ta" ? cat.labelTa : cat.labelEn}
                </button>
              ))}
            </div>

            <div className="quick-cards-grid">
              {PUBLIC_SERVICE_CATEGORIES[activeServiceTab].phrases.map((phrase) => (
                <button
                  key={phrase.id}
                  className="quick-card-btn"
                  onClick={() =>
                    addMessage({
                      sender: "deaf",
                      en: phrase.en,
                      ta: phrase.ta,
                      confidence: 1.0,
                      source: "Quick Service Card",
                    })
                  }
                >
                  <span className="qc-main">
                    {outputLang === "ta" ? phrase.ta : phrase.en}
                  </span>
                  <span className="qc-sub">
                    {outputLang === "ta" ? phrase.en : phrase.ta}
                  </span>
                </button>
              ))}
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}