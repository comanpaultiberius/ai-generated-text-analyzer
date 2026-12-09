#!/usr/bin/env python3

import argparse
import math
import re
import statistics
import sys
from collections import Counter

# --------------------------------------------------------------------------
# Language resources (extend freely for other languages)
# --------------------------------------------------------------------------

STOPWORDS = {
    "ro": {
        "și", "sau", "dar", "iar", "însă", "că", "să", "de", "la", "cu", "pe",
        "un", "o", "in", "în", "din", "pentru", "ca", "nu", "se", "este",
        "sunt", "a", "al", "ai", "ale", "acest", "această", "acestor",
        "acesta", "aceasta", "care", "ce", "cum", "unde", "cine", "mai",
        "foarte", "atât", "atât de", "deci", "astfel", "dacă", "fie", "iar",
        "prin", "spre", "peste", "sub", "fără", "până", "după", "asupra",
    },
    "en": {
        "the", "a", "an", "and", "or", "but", "if", "then", "so", "of",
        "to", "in", "on", "at", "for", "with", "by", "as", "is", "are",
        "was", "were", "be", "been", "being", "this", "that", "these",
        "those", "it", "its", "they", "them", "their", "which", "who",
        "what", "when", "where", "how", "not", "no", "yes", "very",
    },
}

# Phrases LLMs (esp. default-tuned assistants) overuse. Not exhaustive.
AI_CONNECTOR_PHRASES = [
    # English
    "moreover", "furthermore", "additionally", "in conclusion",
    "it is important to note", "it is worth noting", "overall,",
    "in summary", "on the other hand", "as a result", "consequently",
    "in today's world", "in the realm of", "delve into", "delving into",
    "it's important to", "navigating the", "unlock the", "unleash",
    "in this article", "let's explore", "plays a crucial role",
    "plays a vital role", "a testament to", "in the ever-evolving",
    "when it comes to", "it's worth mentioning", "not only... but also",
    # Romanian
    "în plus", "de asemenea", "cu toate acestea", "în concluzie",
    "este important de menționat", "este esențial", "un rol crucial",
    "un rol esențial", "pe de altă parte", "în lumea de azi",
    "în peisajul actual", "pe măsură ce", "haideți să explorăm",
    "merită menționat", "nu doar... ci și", "în cele din urmă",
    "un aspect fundamental", "joacă un rol important",
]

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+(?=[A-ZĂÂÎȘȚ0-9\"'„])")
WORD_RE = re.compile(r"[A-Za-zĂÂÎȘȚăâîșț0-9]+(?:'[A-Za-zĂÂÎȘȚăâîșț]+)?", re.UNICODE)


# --------------------------------------------------------------------------
# Tokenization helpers
# --------------------------------------------------------------------------

def split_sentences(text: str):
    text = text.strip()
    if not text:
        return []
    parts = SENTENCE_SPLIT_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


def tokenize_words(text: str):
    return WORD_RE.findall(text.lower())


def ngrams(tokens, n):
    return list(zip(*[tokens[i:] for i in range(n)]))


# --------------------------------------------------------------------------
# Feature computations
# --------------------------------------------------------------------------

def sentence_length_stats(sentences):
    lengths = [len(tokenize_words(s)) for s in sentences if tokenize_words(s)]
    if len(lengths) < 2:
        return {"mean": (lengths[0] if lengths else 0), "std": 0.0,
                "cv": 0.0, "burstiness": 0.0, "n_sentences": len(lengths)}
    mean = statistics.mean(lengths)
    std = statistics.pstdev(lengths)
    cv = std / mean if mean else 0.0
    # Burstiness (Goh & Barabási style): (std - mean) / (std + mean)
    # closer to -1 => very uniform (more "machine-like"); closer to +1 => bursty/human-like
    burstiness = (std - mean) / (std + mean) if (std + mean) else 0.0
    return {"mean": mean, "std": std, "cv": cv, "burstiness": burstiness,
            "n_sentences": len(lengths)}


def lexical_diversity(tokens):
    if not tokens:
        return 0.0
    types = set(tokens)
    ttr = len(types) / len(tokens)
    # Root TTR (Guiraud's index) - less sensitive to text length than raw TTR
    root_ttr = len(types) / math.sqrt(len(tokens)) if tokens else 0.0
    return {"ttr": ttr, "root_ttr": root_ttr}


def word_length_stats(tokens):
    if not tokens:
        return {"mean": 0.0, "std": 0.0, "cv": 0.0}
    lengths = [len(t) for t in tokens]
    mean = statistics.mean(lengths)
    std = statistics.pstdev(lengths)
    cv = std / mean if mean else 0.0
    return {"mean": mean, "std": std, "cv": cv}


def repeated_ngram_ratio(tokens, n=3):
    grams = ngrams(tokens, n)
    if not grams:
        return 0.0
    counts = Counter(grams)
    repeated = sum(c for c in counts.values() if c > 1)
    return repeated / len(grams)


def stopword_ratio(tokens, lang_hint=None):
    if not tokens:
        return 0.0
    if lang_hint and lang_hint in STOPWORDS:
        stops = STOPWORDS[lang_hint]
    else:
        # union of all known lists; rough but language-agnostic fallback
        stops = set().union(*STOPWORDS.values())
    hits = sum(1 for t in tokens if t in stops)
    return hits / len(tokens)


def connector_density(text: str):
    low = text.lower()
    hits = sum(low.count(p) for p in AI_CONNECTOR_PHRASES)
    words = max(1, len(tokenize_words(text)))
    # hits per 1000 words
    return (hits / words) * 1000


def punctuation_variety(text: str, n_sentences: int):
    marks = re.findall(r"[,;:\-–—()\"'…!?]", text)
    variety = len(set(marks))
    density = len(marks) / max(1, n_sentences)
    return {"variety": variety, "density": density}


def optional_perplexity(text: str, model_name: str):
    """
    Best-effort perplexity via a local/cached HuggingFace causal LM.
    Returns None if transformers/torch aren't available or the model
    can't be loaded (e.g., no internet / not cached). Lower perplexity +
    low burstiness together are a stronger AI-generation signal.
    """
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        return None
    try:
        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        model.eval()
        enc = tok(text, return_tensors="pt", truncation=True, max_length=1024)
        with torch.no_grad():
            out = model(**enc, labels=enc["input_ids"])
        return math.exp(out.loss.item())
    except Exception:
        return None


# --------------------------------------------------------------------------
# Composite scoring
# --------------------------------------------------------------------------

def score_text(text: str, lang_hint=None, model_name=None):
    sentences = split_sentences(text)
    tokens = tokenize_words(text)

    if len(tokens) < 40:
        warning = ("Text is quite short (<40 words). Stylometric signals "
                   "are unreliable at this length — treat any verdict here "
                   "as very low confidence.")
    else:
        warning = None

    sls = sentence_length_stats(sentences)
    lex = lexical_diversity(tokens)
    wls = word_length_stats(tokens)
    rep3 = repeated_ngram_ratio(tokens, 3)
    rep4 = repeated_ngram_ratio(tokens, 4)
    stop_ratio = stopword_ratio(tokens, lang_hint)
    conn = connector_density(text)
    punct = punctuation_variety(text, sls["n_sentences"] or 1)

    perplexity = optional_perplexity(text, model_name) if model_name else None

    # ---- Heuristic points system (0-100, higher = more "AI-like") -------
    # Each sub-score is intentionally simple & inspectable, not a trained
    # classifier. Tune thresholds against your own labeled samples if you
    # can — these are reasonable defaults, not calibrated ground truth.
    points = 0
    max_points = 0
    breakdown = []

    def add(name, condition_value, weight, detail):
        nonlocal points, max_points
        max_points += weight
        awarded = weight * condition_value  # condition_value in [0,1]
        points += awarded
        breakdown.append((name, awarded, weight, detail))

    # Low burstiness (uniform sentence length) -> more AI-like
    # burstiness ranges ~[-1, 1]; map -1..0.3 to 1..0 suspicion
    b = sls["burstiness"]
    burst_suspicion = max(0.0, min(1.0, (0.3 - b) / (0.3 + 1.0)))
    add("Low sentence-length variety (burstiness)", burst_suspicion, 25,
        f"burstiness={b:.2f} (near -1 = very uniform, near +1 = bursty/human-like)")

    # Low lexical diversity (root TTR) -> more AI-like, but scale with length
    rttr = lex["root_ttr"]
    # rough expectation: healthy root TTR for medium text is >6; very repetitive <3
    lex_suspicion = max(0.0, min(1.0, (6.0 - rttr) / 4.0))
    add("Low lexical diversity (root TTR)", lex_suspicion, 15,
        f"root_ttr={rttr:.2f}, raw_ttr={lex['ttr']:.2f}")

    # Low word-length variability -> more AI-like
    wcv = wls["cv"]
    wlen_suspicion = max(0.0, min(1.0, (0.55 - wcv) / 0.55))
    add("Uniform word lengths", wlen_suspicion, 10,
        f"word_length_cv={wcv:.2f}")

    # Repetition of 3/4-grams beyond normal
    rep_suspicion = max(0.0, min(1.0, (rep3 - 0.05) / 0.20))
    add("Repeated 3-gram ratio", rep_suspicion, 10,
        f"repeated_3gram_ratio={rep3:.2f}, repeated_4gram_ratio={rep4:.2f}")

    # AI-connector phrase density
    conn_suspicion = max(0.0, min(1.0, conn / 8.0))  # 8+ hits/1000 words = strong
    add("AI-style discourse connectors ('moreover', 'în plus', etc.)",
        conn_suspicion, 25, f"density={conn:.2f} per 1000 words")

    # Punctuation variety - low variety/density -> more AI-like
    pv = punct["variety"]
    punct_suspicion = max(0.0, min(1.0, (5 - pv) / 5.0))
    add("Low punctuation variety", punct_suspicion, 10,
        f"distinct_marks={pv}, marks_per_sentence={punct['density']:.2f}")

    # Perplexity, if available (lower perplexity -> more AI-like, esp. combined
    # with low burstiness). This is a coarse, unnormalized mapping.
    if perplexity is not None:
        perp_suspicion = max(0.0, min(1.0, (60 - perplexity) / 50.0))
        add("Low language-model perplexity", perp_suspicion, 25,
            f"perplexity={perplexity:.1f} (model={model_name})")

    composite = (points / max_points) * 100 if max_points else 0.0

    if composite >= 65:
        verdict = "Likely AI-generated (or heavily AI-edited)"
    elif composite >= 40:
        verdict = "Uncertain / mixed signals"
    else:
        verdict = "Likely human-written"

    return {
        "composite_score": composite,
        "verdict": verdict,
        "warning": warning,
        "n_words": len(tokens),
        "n_sentences": sls["n_sentences"],
        "breakdown": breakdown,
        "raw": {
            "sentence_stats": sls,
            "lexical_diversity": lex,
            "word_length_stats": wls,
            "repeated_3gram_ratio": rep3,
            "repeated_4gram_ratio": rep4,
            "stopword_ratio": stop_ratio,
            "connector_density": conn,
            "punctuation": punct,
            "perplexity": perplexity,
        },
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def print_report(result):
    print("=" * 70)
    print("AI-TEXT HEURISTIC REPORT (not a definitive verdict)")
    print("=" * 70)
    print(f"Words analyzed     : {result['n_words']}")
    print(f"Sentences analyzed : {result['n_sentences']}")
    if result["warning"]:
        print(f"\n⚠  {result['warning']}")
    print(f"\nComposite suspicion score : {result['composite_score']:.1f} / 100")
    print(f"Verdict                   : {result['verdict']}")
    print("\nSignal breakdown (higher 'awarded' = more AI-like on that axis):")
    print("-" * 70)
    for name, awarded, weight, detail in result["breakdown"]:
        print(f"  {name:<55} {awarded:5.1f}/{weight:<3}  ({detail})")
    print("-" * 70)
    print("\nRemember: this is a heuristic aid, not proof. Short texts, skilled\n"
          "editing, non-native phrasing, or unusual personal style can all\n"
          "push the score in either direction. Use judgment, not automation,\n"
          "for any decision that affects a person.")


def main():
    parser = argparse.ArgumentParser(description="Heuristic AI-generated text detector.")
    parser.add_argument("--file", help="Path to a text file to analyze.")
    parser.add_argument("--text", help="Raw text to analyze (quote it).")
    parser.add_argument("--lang", choices=["ro", "en"], default=None,
                         help="Language hint for stopword ratio (optional).")
    parser.add_argument("--model", default=None,
                         help="Optional local/cached HF model name for perplexity, e.g. 'gpt2'.")
    args = parser.parse_args()

    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            text = f.read()
    elif args.text:
        text = args.text
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        parser.error("Provide --file, --text, or pipe text via stdin.")
        return

    result = score_text(text, lang_hint=args.lang, model_name=args.model)
    print_report(result)


if __name__ == "__main__":
    main()
