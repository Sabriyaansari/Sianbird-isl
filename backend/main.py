import base64
import os
import re
from typing import List, Optional, Literal
import cv2
import mediapipe as mp
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(
    title="SignBridge – ISL Translator API",
    description="Prototype backend for hand landmark sign classification, Tanglish intent normalization, and Tamil Nadu public service phrases.",
    version="0.1.0-demo",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

class LandmarkPoint(BaseModel):
    x: float
    y: float
    z: float = 0.0


class LandmarkRequest(BaseModel):
    landmarks: List[LandmarkPoint]
    handedness: Optional[str] = "Right"


class ImageFrameRequest(BaseModel):
    image_base64: str


class SpeechNormalizeRequest(BaseModel):
    transcript: str
    confidence: float = 0.85
    speech_lang: Literal["ta-IN", "en-IN"] = "en-IN"
    target_output_lang: Literal["en", "ta"] = "en"


# ---------------------------------------------------------------------------
# Prototype Demo ISL Vocabulary (6 Distinct Static Hand Shapes)
# ---------------------------------------------------------------------------

DEMO_SIGNS = {
    "HELP": {
        "sign_label": "Open Palm (5 fingers)",
        "en": "I need help.",
        "ta": "எனக்கு உதவி வேண்டும்.",
    },
    "DOCTOR": {
        "sign_label": "Index Finger Up (1 finger)",
        "en": "I need a doctor.",
        "ta": "எனக்கு டாக்டர் வேண்டும்.",
    },
    "PAIN": {
        "sign_label": "Two Fingers Up (2 fingers)",
        "en": "I have pain.",
        "ta": "எனக்கு வலி உள்ளது.",
    },
    "MEDICINE": {
        "sign_label": "Three Fingers Up (3 fingers)",
        "en": "I need medicine.",
        "ta": "எனக்கு மருந்து வேண்டும்.",
    },
    "EMERGENCY": {
        "sign_label": "Closed Fist",
        "en": "Emergency! I need urgent help.",
        "ta": "அவசரம்! உடனடி உதவி வேண்டும்.",
    },
    "YES": {
        "sign_label": "Thumbs Up",
        "en": "Yes, I understand.",
        "ta": "ஆம், எனக்குப் புரிகிறது.",
    },
}

PUBLIC_SERVICE_CATEGORIES = {
    "hospital": {
        "label_en": "Hospital",
        "label_ta": "மருத்துவமனை",
        "phrases": [
            {"id": "h_pain", "en": "I have pain.", "ta": "எனக்கு வலி உள்ளது."},
            {"id": "h_emergency", "en": "This is an emergency!", "ta": "இது அவசர நிலை!"},
            {"id": "h_doctor", "en": "I need a doctor.", "ta": "எனக்கு டாக்டர் வேண்டும்."},
            {"id": "h_medicine", "en": "I need medicine.", "ta": "எனக்கு மருந்து வேண்டும்."},
            {"id": "h_help", "en": "Please help me.", "ta": "தயவுசெய்து எனக்கு உதவுங்கள்."},
        ],
    },
    "police": {
        "label_en": "Police Station",
        "label_ta": "காவல் நிலையம்",
        "phrases": [
            {"id": "p_help", "en": "I need police help.", "ta": "எனக்கு காவல்துறை உதவி வேண்டும்."},
            {"id": "p_lost", "en": "I lost something important.", "ta": "நான் முக்கியமான பொருளைத் தொலைத்துவிட்டேன்."},
            {"id": "p_report", "en": "I want to report an incident.", "ta": "நான் ஒரு புகார் அளிக்க விரும்புகிறேன்."},
        ],
    },
    "bank": {
        "label_en": "Bank",
        "label_ta": "வங்கி",
        "phrases": [
            {"id": "b_open", "en": "I want to open a bank account.", "ta": "நான் வங்கிக் கணக்கு தொடங்க வேண்டும்."},
            {"id": "b_withdraw", "en": "I want to withdraw money.", "ta": "நான் பணம் எடுக்க வேண்டும்."},
            {"id": "b_deposit", "en": "I want to deposit money.", "ta": "நான் பணம் செலுத்த வேண்டும்."},
            {"id": "b_balance", "en": "I want to check my account balance.", "ta": "என் கணக்கு இருப்பை அறிய வேண்டும்."},
        ],
    },
    "government": {
        "label_en": "Government Office",
        "label_ta": "அரசு அலுவலகம்",
        "phrases": [
            {"id": "g_app", "en": "I am here to submit an application.", "ta": "நான் விண்ணப்பம் சமர்ப்பிக்க வந்துள்ளேன்."},
            {"id": "g_docs", "en": "I have brought my documents.", "ta": "நான் என் ஆவணங்களைக் கொண்டு வந்துள்ளேன்."},
            {"id": "g_cert", "en": "I need a certificate.", "ta": "எனக்கு சான்றிதழ் வேண்டும்."},
            {"id": "g_assist", "en": "Please assist me with this form.", "ta": "இந்தப் படிவத்தை நிரப்ப உதவுங்கள்."},
        ],
    },
}

# ---------------------------------------------------------------------------
# Tanglish / Code-Switched Meaning-Preserving Rules
# ---------------------------------------------------------------------------

TANGLISH_INTENT_RULES = [
    {
        "patterns": [r"doctor.*pain", r"pain.*irukku", r"vali.*irukku", r"doctor.*vali"],
        "en": "Doctor, I am experiencing pain.",
        "ta": "டாக்டர், எனக்கு வலி உள்ளது.",
    },
    {
        "patterns": [r"need help.*udhavi", r"udhavi\s*venum", r"help\s*pannunga", r"udhavi\s*seiyunga"],
        "en": "I need help, please assist me.",
        "ta": "எனக்கு உதவி வேண்டும், தயவுசெய்து உதவுங்கள்.",
    },
    {
        "patterns": [r"bank\s*account.*open", r"account\s*open\s*pannanum", r"kanakku.*thodanganum"],
        "en": "I want to open a bank account.",
        "ta": "நான் வங்கிக் கணக்கு தொடங்க வேண்டும்.",
    },
    {
        "patterns": [r"panam\s*edukkanum", r"withdraw\s*pannanum", r"money\s*edukkanum"],
        "en": "I want to withdraw money.",
        "ta": "நான் பணம் எடுக்க வேண்டும்.",
    },
    {
        "patterns": [r"balance\s*check", r"balance\s*evlo", r"iruppu\s*evlo"],
        "en": "I want to check my account balance.",
        "ta": "என் கணக்கு இருப்பைச் சரிபார்க்க வேண்டும்.",
    },
    {
        "patterns": [r"what\s*problem", r"enna\s*prachinai", r"enna\s*aachu", r"enge\s*valikkudhu"],
        "en": "What problem are you experiencing?",
        "ta": "உங்களுக்கு என்ன பிரச்சினை உள்ளது?",
    },
    {
        "patterns": [r"wait\s*pannunga", r"konjam\s*wait", r"please\s*wait"],
        "en": "Please wait for a moment.",
        "ta": "தயவுசெய்து சற்று காத்திருக்கவும்.",
    },
    {
        "patterns": [r"id\s*card", r"aadhaar", r"document.*kattunga", r"document.*kodunga"],
        "en": "Please show your ID or documents.",
        "ta": "தயவுசெய்து உங்கள் அடையாள அட்டை அல்லது ஆவணங்களைக் காட்டுங்கள்.",
    },
    {
        "patterns": [r"marundhu\s*venum", r"medicine\s*venum", r"tablet\s*venum"],
        "en": "I need medicine.",
        "ta": "எனக்கு மருந்து வேண்டும்.",
    },
    {
        "patterns": [r"police.*complaint", r"complaint\s*pannanum", r"pugar\s*kodukkanum"],
        "en": "I want to file a complaint.",
        "ta": "நான் புகார் அளிக்க வேண்டும்.",
    },
]

WORD_FALLBACK_MAP = {
    "enakku": ("to me / I have", "எனக்கு"),
    "venum": ("need", "வேண்டும்"),
    "pannanum": ("want to do", "செய்ய வேண்டும்"),
    "irukku": ("is present", "உள்ளது"),
    "udhavi": ("help", "உதவி"),
    "vali": ("pain", "வலி"),
    "marundhu": ("medicine", "மருந்து"),
    "panam": ("money", "பணம்"),
    "konjam": ("a little", "சற்று"),
    "sollunga": ("please tell", "சொல்லுங்கள்"),
    "kattunga": ("please show", "காட்டுங்கள்"),
    "vaanga": ("please come", "வாருங்கள்"),
    "ukkaaringa": ("please sit", "அமருங்கள்"),
}


def classify_landmarks_geometry(pts: List[LandmarkPoint]):
    if len(pts) != 21:
        return None, 0.0

    wrist = pts[0]
    index_mcp = pts[5]
    palm_size = float(np.hypot(index_mcp.x - wrist.x, index_mcp.y - wrist.y))
    if palm_size < 0.03:
        return None, 0.0

    index_up = pts[8].y < pts[6].y - 0.12 * palm_size
    middle_up = pts[12].y < pts[10].y - 0.12 * palm_size
    ring_up = pts[16].y < pts[14].y - 0.12 * palm_size
    pinky_up = pts[20].y < pts[18].y - 0.12 * palm_size

    thumb_out = np.hypot(pts[4].x - pts[17].x, pts[4].y - pts[17].y) > 1.15 * palm_size
    thumb_vertical_up = (
        pts[4].y < pts[3].y - 0.12 * palm_size
        and pts[4].y < pts[5].y - 0.15 * palm_size
        and not index_up
        and not middle_up
        and not ring_up
        and not pinky_up
    )

    extended_4 = [index_up, middle_up, ring_up, pinky_up]
    count_4 = sum(extended_4)

    if count_4 == 4 and thumb_out:
        return "HELP", 0.91
    if index_up and not middle_up and not ring_up and not pinky_up:
        return "DOCTOR", 0.88
    if index_up and middle_up and not ring_up and not pinky_up:
        return "PAIN", 0.86
    if index_up and middle_up and ring_up and not pinky_up:
        return "MEDICINE", 0.83
    if thumb_vertical_up:
        return "YES", 0.87
    if count_4 == 0 and not thumb_out:
        return "EMERGENCY", 0.84

    return "HELP", 0.42


_hand_landmarker = None


def get_hand_landmarker():
    global _hand_landmarker
    if _hand_landmarker is not None:
        return _hand_landmarker

    model_path = "hand_landmarker.task"
    if not os.path.exists(model_path):
        return None

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=2,
    )
    _hand_landmarker = HandLandmarker.create_from_options(options)
    return _hand_landmarker


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "mode": "prototype-demo",
        "supported_demo_signs": list(DEMO_SIGNS.keys()),
    }


@app.get("/api/phrases")
def get_phrases():
    return {"categories": PUBLIC_SERVICE_CATEGORIES, "demo_signs": DEMO_SIGNS}


@app.post("/api/classify-landmarks")
def classify_landmarks(req: LandmarkRequest):
    sign_key, confidence = classify_landmarks_geometry(req.landmarks)
    if not sign_key or confidence < 0.55:
        return {
            "recognised": False,
            "requires_confirmation": False,
            "confidence": round(confidence, 2),
            "message": "Sign not recognised. Please show the sign again.",
        }

    entry = DEMO_SIGNS[sign_key]
    return {
        "recognised": True,
        "requires_confirmation": confidence < 0.78,
        "sign_id": sign_key,
        "sign_label": entry["sign_label"],
        "confidence": round(confidence, 2),
        "text_en": entry["en"],
        "text_ta": entry["ta"],
        "demo_notice": "Demo vocabulary match (6-sign prototype).",
    }


@app.post("/api/classify-frame")
def classify_frame(req: ImageFrameRequest):
    detector = get_hand_landmarker()
    if detector is None:
        raise HTTPException(
            status_code=501,
            detail="Server-side frame tracking requires 'hand_landmarker.task' in backend/. Browser hand tracking already works without it.",
        )

    try:
        header_split = req.image_base64.split(",")[-1]
        img_bytes = base64.b64decode(header_split)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Invalid image")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image frame: {exc}")

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    results = detector.detect(mp_image)

    if not results.hand_landmarks:
        return {
            "recognised": False,
            "hand_detected": False,
            "confidence": 0.0,
            "message": "No hand detected in frame.",
        }

    lm_list = [
        LandmarkPoint(x=lm.x, y=lm.y, z=lm.z)
        for lm in results.hand_landmarks[0]
    ]
    return classify_landmarks(LandmarkRequest(landmarks=lm_list))


@app.post("/api/normalize-speech")
def normalize_speech(req: SpeechNormalizeRequest):
    raw = req.transcript.strip()
    if not raw or req.confidence < 0.45:
        return {
            "understood": False,
            "confidence": round(req.confidence, 2),
            "message": "We couldn't hear that clearly. Please speak again.",
        }

    lower = raw.lower()
    contains_tamil_script = bool(re.search(r"[\u0B80-\u0BFF]", raw))
    contains_tanglish = any(k in lower for k in WORD_FALLBACK_MAP.keys())

    for rule in TANGLISH_INTENT_RULES:
        for pat in rule["patterns"]:
            if re.search(pat, lower):
                return {
                    "understood": True,
                    "raw_transcript": raw,
                    "detected_style": "Tanglish / Mixed" if contains_tanglish else ("Tamil" if contains_tamil_script else "English"),
                    "text_en": rule["en"],
                    "text_ta": rule["ta"],
                    "confidence": round(max(req.confidence, 0.85), 2),
                    "meaning_preserved": True,
                }

    detected_style = (
        "Tamil + English (Mixed)"
        if (contains_tamil_script and re.search(r"[a-zA-Z]", raw)) or contains_tanglish
        else ("Tamil" if contains_tamil_script else "English")
    )

    return {
        "understood": True,
        "raw_transcript": raw,
        "detected_style": detected_style,
        "text_en": raw,
        "text_ta": raw,
        "confidence": round(req.confidence, 2),
        "meaning_preserved": False,
    }