export const DEMO_SIGNS = {
  HELP: {
    id: "HELP",
    gestureGuide: "Open Palm (all 5 fingers open)",
    en: "I need help.",
    ta: "எனக்கு உதவி வேண்டும்.",
  },
  DOCTOR: {
    id: "DOCTOR",
    gestureGuide: "Index Finger Up (1 finger)",
    en: "I need a doctor.",
    ta: "எனக்கு டாக்டர் வேண்டும்.",
  },
  PAIN: {
    id: "PAIN",
    gestureGuide: "Two Fingers Up (V sign)",
    en: "I have pain.",
    ta: "எனக்கு வலி உள்ளது.",
  },
  MEDICINE: {
    id: "MEDICINE",
    gestureGuide: "Three Fingers Up (3 fingers)",
    en: "I need medicine.",
    ta: "எனக்கு மருந்து வேண்டும்.",
  },
  EMERGENCY: {
    id: "EMERGENCY",
    gestureGuide: "Closed Fist",
    en: "Emergency! I need urgent help.",
    ta: "அவசரம்! உடனடி உதவி வேண்டும்.",
  },
  YES: {
    id: "YES",
    gestureGuide: "Thumbs Up",
    en: "Yes, I understand.",
    ta: "ஆம், எனக்குப் புரிகிறது.",
  },
};

export const PUBLIC_SERVICE_CATEGORIES = {
  hospital: {
    id: "hospital",
    labelEn: "Hospital",
    labelTa: "மருத்துவமனை",
    icon: "🏥",
    phrases: [
      { id: "h1", en: "I have pain.", ta: "எனக்கு வலி உள்ளது." },
      { id: "h2", en: "Emergency! I need urgent help.", ta: "அவசரம்! உடனடி உதவி வேண்டும்." },
      { id: "h3", en: "I need a doctor.", ta: "எனக்கு டாக்டர் வேண்டும்." },
      { id: "h4", en: "I need medicine.", ta: "எனக்கு மருந்து வேண்டும்." },
      { id: "h5", en: "I need help.", ta: "எனக்கு உதவி வேண்டும்." },
    ],
  },
  police: {
    id: "police",
    labelEn: "Police Station",
    labelTa: "காவல் நிலையம்",
    icon: "🚓",
    phrases: [
      { id: "p1", en: "I need help.", ta: "எனக்கு உதவி வேண்டும்." },
      { id: "p2", en: "I lost something important.", ta: "நான் முக்கியமான பொருளைத் தொலைத்துவிட்டேன்." },
      { id: "p3", en: "I want to report an incident.", ta: "நான் ஒரு புகார் அளிக்க விரும்புகிறேன்." },
    ],
  },
  bank: {
    id: "bank",
    labelEn: "Bank",
    labelTa: "வங்கி",
    icon: "🏦",
    phrases: [
      { id: "b1", en: "I want to open a bank account.", ta: "நான் வங்கிக் கணக்கு தொடங்க வேண்டும்." },
      { id: "b2", en: "I want to withdraw money.", ta: "நான் பணம் எடுக்க வேண்டும்." },
      { id: "b3", en: "I want to deposit money.", ta: "நான் பணம் செலுத்த வேண்டும்." },
      { id: "b4", en: "I want to check my account balance.", ta: "என் கணக்கு இருப்பை அறிய வேண்டும்." },
    ],
  },
  government: {
    id: "government",
    labelEn: "Government Office",
    labelTa: "அரசு அலுவலகம்",
    icon: "🏛️",
    phrases: [
      { id: "g1", en: "I want to submit an application.", ta: "நான் விண்ணப்பம் சமர்ப்பிக்க வேண்டும்." },
      { id: "g2", en: "I have brought my documents.", ta: "நான் என் ஆவணங்களைக் கொண்டு வந்துள்ளேன்." },
      { id: "g3", en: "I need a certificate.", ta: "எனக்கு சான்றிதழ் வேண்டும்." },
      { id: "g4", en: "Please assist me with this form.", ta: "இந்தப் படிவத்தில் எனக்கு உதவுங்கள்." },
    ],
  },
};

/**
 * Geometric prototype classifier on MediaPipe 21-point hand landmarks.
 * Clearly scoped to 6 distinct demo hand shapes for prototype testing.
 */
export function classifyHandLandmarksLocal(landmarks) {
  if (!landmarks || landmarks.length !== 21) {
    return { recognised: false, confidence: 0 };
  }

  const wrist = landmarks[0];
  const indexMcp = landmarks[5];
  const palmSize = Math.hypot(indexMcp.x - wrist.x, indexMcp.y - wrist.y);
  if (palmSize < 0.03) {
    return { recognised: false, confidence: 0 };
  }

  const indexUp = landmarks[8].y < landmarks[6].y - 0.12 * palmSize;
  const middleUp = landmarks[12].y < landmarks[10].y - 0.12 * palmSize;
  const ringUp = landmarks[16].y < landmarks[14].y - 0.12 * palmSize;
  const pinkyUp = landmarks[20].y < landmarks[18].y - 0.12 * palmSize;

  const thumbOut =
    Math.hypot(landmarks[4].x - landmarks[17].x, landmarks[4].y - landmarks[17].y) >
    1.15 * palmSize;
  const thumbVerticalUp =
    landmarks[4].y < landmarks[3].y - 0.12 * palmSize &&
    landmarks[4].y < landmarks[5].y - 0.15 * palmSize &&
    !indexUp &&
    !middleUp &&
    !ringUp &&
    !pinkyUp;

  const count4 = [indexUp, middleUp, ringUp, pinkyUp].filter(Boolean).length;

  let signId = null;
  let confidence = 0;

  if (count4 === 4 && thumbOut) {
    signId = "HELP";
    confidence = 0.91;
  } else if (indexUp && !middleUp && !ringUp && !pinkyUp) {
    signId = "DOCTOR";
    confidence = 0.88;
  } else if (indexUp && middleUp && !ringUp && !pinkyUp) {
    signId = "PAIN";
    confidence = 0.86;
  } else if (indexUp && middleUp && ringUp && !pinkyUp) {
    signId = "MEDICINE";
    confidence = 0.83;
  } else if (thumbVerticalUp) {
    signId = "YES";
    confidence = 0.87;
  } else if (count4 === 0 && !thumbOut) {
    signId = "EMERGENCY";
    confidence = 0.84;
  } else {
    // Uncertain / intermediate hand posture
    return {
      recognised: false,
      requiresConfirmation: false,
      confidence: 0.42,
      message: "Sign not recognised. Please show the sign again.",
    };
  }

  const sign = DEMO_SIGNS[signId];
  return {
    recognised: true,
    requiresConfirmation: confidence < 0.78,
    signId,
    signLabel: sign.gestureGuide,
    confidence,
    textEn: sign.en,
    textTa: sign.ta,
  };
}