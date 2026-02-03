from fastapi import FastAPI
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from rapidfuzz import fuzz
from unidecode import unidecode
import re
from typing import List, Optional, Dict, Any

app = FastAPI(title="SmartNest AI Feedback Service", version="1.0.0")

# ===== Modelo Deep Learning (embeddings) =====
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)

# ===== Normalización =====
def normalize_text(s: str) -> str:
    s = s.strip().lower()
    s = unidecode(s)  # quita tildes
    s = re.sub(r"[^a-z0-9ñ\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# ===== Fonética ES simple (tolerancia pronunciación/ASR) =====
def spanish_phonetic_key(s: str) -> str:
    s = normalize_text(s)
    if not s:
        return s

    s = s.replace("h", "")
    s = s.replace("ll", "y")
    s = s.replace("v", "b")
    s = s.replace("qu", "k")
    s = re.sub(r"c(?=[ei])", "s", s)  # ce/ci -> se/si
    s = s.replace("z", "s")
    s = s.replace("ch", "x")
    s = s.replace("j", "x")
    s = re.sub(r"g(?=[ei])", "x", s)  # ge/gi -> xe/xi
    s = s.replace("rr", "r")
    s = re.sub(r"(.)\1+", r"\1", s)   # reduce dobles: rrr -> r

    # reduce vocales (mantén la primera)
    first = s[0]
    rest = re.sub(r"[aeiou]", "", s[1:])
    s = (first + rest).replace(" ", "")
    return s

# ===== Scores =====
def lexical_similarity(a: str, b: str) -> float:
    a_n, b_n = normalize_text(a), normalize_text(b)
    r1 = fuzz.ratio(a_n, b_n) / 100.0
    r2 = fuzz.partial_ratio(a_n, b_n) / 100.0
    r3 = fuzz.token_set_ratio(a_n, b_n) / 100.0
    return float(max(r1, r2, r3))

def phonetic_similarity(a: str, b: str) -> float:
    pa, pb = spanish_phonetic_key(a), spanish_phonetic_key(b)
    if not pa or not pb:
        return 0.0
    return float(fuzz.ratio(pa, pb) / 100.0)

def semantic_similarity(a: str, b: str) -> float:
    emb = embedder.encode([a, b], normalize_embeddings=True)
    return float(cosine_similarity([emb[0]], [emb[1]])[0][0])

def combined_final_score(expected: str, answer: str) -> Dict[str, float]:
    sem = semantic_similarity(expected, answer)
    lex = lexical_similarity(expected, answer)
    pho = phonetic_similarity(expected, answer)

    exp_len = len(normalize_text(expected).split())
    ans_len = len(normalize_text(answer).split())

    # Palabras cortas: pesa más pronunciación/ortografía
    if exp_len <= 2 and ans_len <= 2:
        final = 0.15 * sem + 0.45 * lex + 0.40 * pho
    else:
        # Frases: pesa más significado
        final = 0.60 * sem + 0.25 * lex + 0.15 * pho

    return {"semantic": sem, "lexical": lex, "phonetic": pho, "final": float(final)}

# ===== Autocorrección a "forma canónica" (busca mejor candidato) =====
def autocorrect_to_candidates(answer: str, candidates: List[str]) -> Dict[str, Any]:
    """
    Devuelve el candidato más cercano por (lexical/fonético).
    Útil para 'patano' -> 'platano' si 'platano' está en candidates.
    """
    best = None
    best_score = -1.0
    best_breakdown = None

    for c in candidates:
        lex = lexical_similarity(answer, c)
        pho = phonetic_similarity(answer, c)
        score = max(lex, pho)  # para autocorrección priorizamos forma/sonido

        if score > best_score:
            best_score = score
            best = c
            best_breakdown = {"lexical": lex, "phonetic": pho, "max_form_score": score}

    return {"corrected": best, "form_score": float(best_score), "form_breakdown": best_breakdown}

# ===== Policy de decisión (esto es tu “agentic policy”) =====
def decide_verdict(final_score: float, thresholds: Dict[str, float]) -> str:
    if final_score >= thresholds["correct"]:
        return "correct"
    if final_score >= thresholds["partial"]:
        return "partial"
    return "wrong"

# ===== Request/Response =====
class EvaluateRequest(BaseModel):
    answer: str = Field(..., description="Texto transcrito por Whisper (o escrito)")
    expected: str = Field(..., description="Respuesta esperada principal")
    alternatives: Optional[List[str]] = Field(default=None, description="Sinónimos/variantes aceptables")
    thresholds: Optional[Dict[str, float]] = Field(
        default=None,
        description="Opcional: {correct:0.78, partial:0.60}. Ajusta por actividad."
    )
    activity_type: Optional[str] = Field(
        default=None,
        description="Opcional: ej. 'vocab', 'phonology', 'reading_comp'. Solo para logging/analítica."
    )

@app.get("/health")
def health():
    return {"status": "ok", "embedding_model": EMBEDDING_MODEL_NAME}

@app.post("/evaluate")
def evaluate(req: EvaluateRequest):
    thresholds = {"correct": 0.78, "partial": 0.60}
    if req.thresholds:
        thresholds.update(req.thresholds)

    # 1) Normalización
    answer_raw = req.answer
    expected_raw = req.expected

    answer_norm = normalize_text(answer_raw)
    expected_norm = normalize_text(expected_raw)

    # 2) Autocorrección contra vocabulario permitido (expected + alternatives)
    candidates = [expected_raw] + (req.alternatives or [])
    auto = autocorrect_to_candidates(answer_raw, candidates)
    corrected = auto["corrected"]

    # 3) Scoring final comparando contra el MEJOR candidato (corregido)
    scores = combined_final_score(corrected, answer_raw)
    verdict = decide_verdict(scores["final"], thresholds)

    # 4) Mensaje breve para UI
    if verdict == "correct":
        message = "¡Correcto!"
    elif verdict == "partial":
        message = "Casi. Tu respuesta está relacionada, intenta decirlo más claro o completo."
    else:
        message = "Intentemos de nuevo. Escucha la pista y vuelve a responder."

    return {
        "activity_type": req.activity_type,
        "models_used": {
            "deep_learning_embedding_model": EMBEDDING_MODEL_NAME,
            "string_similarity": "rapidfuzz (ratio/partial/token_set)",
            "phonetic_normalization": "spanish_phonetic_key (rule-based)"
        },
        "input": {
            "answer_raw": answer_raw,
            "answer_norm": answer_norm,
            "expected_raw": expected_raw,
            "expected_norm": expected_norm
        },
        "autocorrect": {
            "candidates": candidates,
            "corrected_best_candidate": corrected,
            "form_score": auto["form_score"],
            "form_breakdown": auto["form_breakdown"]
        },
        "scores": scores,
        "thresholds": thresholds,
        "verdict": verdict,
        "message": message
    }

# Run:
# uvicorn main:app --reload --port 8000
