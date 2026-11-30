const TANGLISH_RULES = [
  {
    patterns: [/doctor.*pain/i, /pain.*irukku/i, /vali.*irukku/i, /doctor.*vali/i],
    en: "Doctor, I am experiencing pain.",
    ta: "டாக்டர், எனக்கு வலி உள்ளது.",
  },
  {
    patterns: [/need help.*udhavi/i, /udhavi\s*venum/i, /help\s*pannunga/i, /udhavi\s*seiyunga/i],
    en: "I need help, please assist me.",
    ta: "எனக்கு உதவி வேண்டும், தயவுசெய்து உதவுங்கள்.",
  },
  {
    patterns: [/bank\s*account.*open/i, /account\s*open\s*pannanum/i, /kanakku.*thodanganum/i],
    en: "I want to open a bank account.",
    ta: "நான் வங்கிக் கணக்கு தொடங்க வேண்டும்.",
  },
  {
    patterns: [/panam\s*edukkanum/i, /withdraw\s*pannanum/i, /money\s*edukkanum/i],
    en: "I want to withdraw money.",
    ta: "நான் பணம் எடுக்க வேண்டும்.",
  },
  {
    patterns: [/balance\s*check/i, /balance\s*evlo/i, /iruppu\s*evlo/i],
    en: "I want to check my account balance.",
    ta: "என் கணக்கு இருப்பைச் சரிபார்க்க வேண்டும்.",
  },
  {
    patterns: [/what\s*problem/i, /enna\s*prachinai/i, /enna\s*aachu/i, /enge\s*valikkudhu/i],
    en: "What problem are you experiencing?",
    ta: "உங்களுக்கு என்ன பிரச்சினை உள்ளது?",
  },
  {
    patterns: [/wait\s*pannunga/i, /konjam\s*wait/i, /please\s*wait/i],
    en: "Please wait for a moment.",
    ta: "தயவுசெய்து சற்று காத்திருக்கவும்.",
  },
  {
    patterns: [/id\s*card/i, /aadhaar/i, /document.*kattunga/i, /document.*kodunga/i],
    en: "Please show your ID or documents.",
    ta: "தயவுசெய்து உங்கள் அடையாள அட்டை அல்லது ஆவணங்களைக் காட்டுங்கள்.",
  },
  {
    patterns: [/marundhu\s*venum/i, /medicine\s*venum/i],
    en: "I need medicine.",
    ta: "எனக்கு மருந்து வேண்டும்.",
  },
  {
    patterns: [/police.*complaint/i, /complaint\s*pannanum/i, /pugar\s*kodukkanum/i],
    en: "I want to file a complaint.",
    ta: "நான் புகார் அளிக்க வேண்டும்.",
  },
];

const TANGLISH_KEYWORDS = [
  "enakku",
  "venum",
  "pannanum",
  "irukku",
  "udhavi",
  "vali",
  "marundhu",
  "panam",
  "konjam",
  "sollunga",
  "kattunga",
  "vaanga",
  "prachinai",
];

export function normalizeSpeechLocal(transcript, confidence = 0.85) {
  const raw = (transcript || "").trim();
  if (!raw || confidence < 0.45) {
    return {
      understood: false,
      confidence,
      message: "We couldn't hear that clearly. Please speak again.",
    };
  }

  const lower = raw.toLowerCase();
  const hasTamilScript = /[\u0B80-\u0BFF]/.test(raw);
  const hasEnglishScript = /[a-zA-Z]/.test(raw);
  const hasTanglish = TANGLISH_KEYWORDS.some((w) => lower.includes(w));

  for (const rule of TANGLISH_RULES) {
    if (rule.patterns.some((pat) => pat.test(lower))) {
      return {
        understood: true,
        rawTranscript: raw,
        detectedStyle: hasTanglish
          ? "Tanglish (Mixed)"
          : hasTamilScript
          ? "Tamil"
          : "English",
        textEn: rule.en,
        textTa: rule.ta,
        confidence: Math.max(confidence, 0.85),
        meaningPreserved: true,
      };
    }
  }

  let detectedStyle = "English";
  if ((hasTamilScript && hasEnglishScript) || hasTanglish) {
    detectedStyle = "Tamil + English (Mixed)";
  } else if (hasTamilScript) {
    detectedStyle = "Tamil";
  }

  return {
    understood: true,
    rawTranscript: raw,
    detectedStyle,
    textEn: raw,
    textTa: raw,
    confidence,
    meaningPreserved: false,
  };
}