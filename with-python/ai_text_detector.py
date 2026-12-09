#!/usr/bin/env python3
"""
ai_text_detector.py - heuristic AI-generated text analyzer (Python edition).

Author: Coman Paul-Tiberius - https://comanpaul.ro

Scores how "AI-generated-like" a text is from transparent stylometric
signals, plus (optionally) language-model perplexity. It is a heuristic
aid, not proof. See readme.md for the signals, flags and limitations.

    python ai_text_detector.py --file mytext.txt
    python ai_text_detector.py --file mytext.txt --model gpt2 --extended
"""

import argparse
import json
import math
import re
import statistics
import sys
import unicodedata
from collections import Counter

# --------------------------------------------------------------------------
# Language resources (extend freely; keep in sync with the Node version)
# --------------------------------------------------------------------------

STOPWORDS = {
    "ro": {
        "și", "sau", "dar", "iar", "însă", "că", "să", "de", "la", "cu", "pe",
        "un", "o", "in", "în", "din", "pentru", "ca", "nu", "se", "este",
        "sunt", "a", "al", "ai", "ale", "acest", "această", "acestor",
        "acesta", "aceasta", "care", "ce", "cum", "unde", "cine", "mai",
        "foarte", "atât", "deci", "astfel", "dacă", "fie", "prin", "spre",
        "peste", "sub", "fără", "până", "după", "asupra",
    },
    "en": {
        "the", "a", "an", "and", "or", "but", "if", "then", "so", "of",
        "to", "in", "on", "at", "for", "with", "by", "as", "is", "are",
        "was", "were", "be", "been", "being", "this", "that", "these",
        "those", "it", "its", "they", "them", "their", "which", "who",
        "what", "when", "where", "how", "not", "no", "yes", "very",
    },
}

# Phrases default-tuned assistants overuse. Matched case-insensitively, on
# whole words, after normalizing apostrophes and Romanian cedilla letters.
AI_PHRASES = [
    # English
    "moreover", "furthermore", "additionally", "in conclusion", "in summary",
    "to summarize", "overall,", "ultimately,", "in essence",
    "it is important to note", "it's important to note", "it is worth noting",
    "it's worth noting", "it's worth mentioning", "it is crucial to",
    "it's crucial to", "plays a crucial role", "plays a vital role",
    "plays a pivotal role", "a testament to", "in today's world",
    "in today's fast-paced", "in today's digital", "in the realm of",
    "in the ever-evolving", "ever-evolving landscape", "rapidly evolving",
    "delve into", "delves into", "delving into", "navigating the",
    "navigate the complexities", "unlock the", "unlock new", "unleash",
    "harness the power", "rich tapestry", "a tapestry of", "embark on",
    "seamlessly", "fostering", "underscores the", "highlights the importance",
    "a myriad of", "multifaceted", "intricate", "pivotal", "paramount",
    "cutting-edge", "game-changer", "let's explore", "let's dive",
    "a deep dive", "in this article", "whether you're", "when it comes to",
    "on the other hand", "as a result", "consequently", "by leveraging",
    "stakeholders alike", "valuable insights",
    # Romanian
    "în plus", "de asemenea", "cu toate acestea", "în concluzie",
    "în rezumat", "este important de menționat", "este important de reținut",
    "este esențial", "este crucial", "un rol crucial", "un rol esențial",
    "un rol vital", "pe de altă parte", "în lumea de azi",
    "în lumea de astăzi", "în era digitală", "în peisajul actual",
    "pe măsură ce", "haideți să explorăm", "merită menționat",
    "în cele din urmă", "un aspect fundamental", "joacă un rol important",
    "o gamă largă de", "o multitudine de", "în continuă evoluție",
    "fără îndoială", "nu în ultimul rând",
]

# Constructions that span arbitrary words ("not only X but also Y").
AI_PATTERNS = [
    r"not only\b[^.!?]{1,80}?\bbut also",
    r"nu doar\b[^.!?]{1,80}?\bci și",
    r"nu numai\b[^.!?]{1,80}?\bci și",
    r"it'?s not just\b[^.!?]{1,60}?\bit'?s",
]

AI_PHRASE_RE = re.compile(
    "|".join(
        [rf"(?<!\w){re.escape(p)}(?!\w)" for p in sorted(AI_PHRASES, key=len, reverse=True)]
        + AI_PATTERNS
    ),
    re.IGNORECASE,
)

WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
SENTENCE_END_RE = re.compile(r"(?<=[.!?…])[\"')\]”’»]*\s+")
LIST_OR_HEADING_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)]|#{1,6})\s+")
PUNCT_RE = re.compile(r"[,;:–—()\"…!?]|(?<=\s)-(?=\s)")

# Minimums below which a signal is skipped instead of guessed.
MIN_SENTENCES = 3
MIN_WORDS = 40
MATTR_WINDOW = 50


# --------------------------------------------------------------------------
# Normalization & tokenization
# --------------------------------------------------------------------------

def normalize(text):
    """NFC, Romanian cedilla -> comma-below letters, curly -> straight apostrophes."""
    text = unicodedata.normalize("NFC", text)
    return (text.replace("ş", "ș").replace("ţ", "ț")
                .replace("Ş", "Ș").replace("Ţ", "Ț")
                .replace("’", "'").replace("‘", "'"))


def tokenize_words(text):
    return WORD_RE.findall(text.lower())


def split_paragraphs(text):
    return [p.strip() for p in re.split(r"\r?\n\s*\r?\n+", text) if p.strip()]


def _starts_lowercase(fragment):
    for ch in fragment:
        if ch.isalnum():
            return ch.islower()
    return False


def split_sentences(text):
    """
    Sentence split that works for any script: break after . ! ? … unless the
    next fragment starts lowercase (abbreviations, "e.g. this"). Paragraphs,
    list items and headings are always separate units, but wrapped prose
    lines inside one paragraph are joined back together.
    """
    sentences = []
    for para in split_paragraphs(text):
        lines = para.splitlines()
        if any(LIST_OR_HEADING_RE.match(l) for l in lines):
            blocks = [l.strip() for l in lines if l.strip()]
        else:
            blocks = [" ".join(l.strip() for l in lines)]
        for block in blocks:
            merged = []
            for part in SENTENCE_END_RE.split(block):
                part = part.strip()
                if not part:
                    continue
                if merged and _starts_lowercase(part):
                    merged[-1] += " " + part
                else:
                    merged.append(part)
            sentences.extend(merged)
    return sentences


def ngrams(tokens, n):
    return list(zip(*[tokens[i:] for i in range(n)]))


def _cv(values):
    if len(values) < 2:
        return 0.0
    m = statistics.mean(values)
    return statistics.pstdev(values) / m if m else 0.0


def clamp01(x):
    return max(0.0, min(1.0, x))


# --------------------------------------------------------------------------
# Core feature computations
# --------------------------------------------------------------------------

def sentence_length_stats(sentences):
    lengths = [n for n in (len(tokenize_words(s)) for s in sentences) if n]
    if not lengths:
        return {"mean": 0.0, "std": 0.0, "cv": 0.0, "burstiness": 0.0, "n_sentences": 0}
    mean = statistics.mean(lengths)
    std = statistics.pstdev(lengths)
    # Burstiness (Goh & Barabási): -1 = perfectly regular, +1 = very bursty.
    burstiness = (std - mean) / (std + mean) if (std + mean) else 0.0
    return {"mean": mean, "std": std, "cv": std / mean if mean else 0.0,
            "burstiness": burstiness, "n_sentences": len(lengths)}


def lexical_diversity(tokens):
    """Raw TTR, root TTR and MATTR (moving-average TTR, length-independent)."""
    if not tokens:
        return {"ttr": 0.0, "root_ttr": 0.0, "mattr": 0.0}
    types = len(set(tokens))
    if len(tokens) <= MATTR_WINDOW:
        mattr = types / len(tokens)
    else:
        window = Counter(tokens[:MATTR_WINDOW])
        ratios = [len(window) / MATTR_WINDOW]
        for i in range(MATTR_WINDOW, len(tokens)):
            old = tokens[i - MATTR_WINDOW]
            window[old] -= 1
            if not window[old]:
                del window[old]
            window[tokens[i]] += 1
            ratios.append(len(window) / MATTR_WINDOW)
        mattr = statistics.mean(ratios)
    return {"ttr": types / len(tokens), "root_ttr": types / math.sqrt(len(tokens)),
            "mattr": mattr}


def word_length_stats(tokens):
    lengths = [len(t) for t in tokens]
    if not lengths:
        return {"mean": 0.0, "std": 0.0, "cv": 0.0}
    return {"mean": statistics.mean(lengths), "std": statistics.pstdev(lengths),
            "cv": _cv(lengths)}


def repeated_ngram_ratio(tokens, n=3):
    grams = ngrams(tokens, n)
    if not grams:
        return 0.0
    counts = Counter(grams)
    return sum(c for c in counts.values() if c > 1) / len(grams)


def stopword_ratio(tokens, lang=None):
    if not tokens:
        return 0.0
    stops = STOPWORDS[lang] if lang in STOPWORDS else set().union(*STOPWORDS.values())
    return sum(1 for t in tokens if t in stops) / len(tokens)


def guess_language(tokens):
    hits = {lang: sum(1 for t in tokens if t in words) for lang, words in STOPWORDS.items()}
    best = max(hits, key=hits.get)
    return best if hits[best] else None


def connector_hits(text):
    found = Counter(m.group(0).lower() for m in AI_PHRASE_RE.finditer(text))
    words = max(1, len(tokenize_words(text)))
    return {"per_1000_words": sum(found.values()) / words * 1000,
            "count": sum(found.values()), "top": found.most_common(8)}


def punctuation_variety(text, n_sentences):
    # Apostrophes and in-word hyphens are spelling, not punctuation choices.
    marks = PUNCT_RE.findall(text)
    return {"variety": len(set(marks)), "density": len(marks) / max(1, n_sentences)}


# --------------------------------------------------------------------------
# Extended (weaker, formatting-level) signals
# --------------------------------------------------------------------------

def paragraph_stats(paragraphs):
    if len(paragraphs) < 2:
        return {"n_paragraphs": len(paragraphs), "sentences_cv": 0.0, "words_cv": 0.0}
    return {
        "n_paragraphs": len(paragraphs),
        "sentences_cv": _cv([len(split_sentences(p)) or 1 for p in paragraphs]),
        "words_cv": _cv([len(tokenize_words(p)) for p in paragraphs]),
    }


def special_characters(raw):
    zero_width = len(re.findall(r"[​-‍⁠﻿]", raw))
    odd_spaces = len(re.findall(r"[   -   　]", raw))
    curly = len(re.findall(r"[“”‘’]", raw))
    straight = len(re.findall(r"[\"']", raw))
    return {"zero_width": zero_width, "odd_spaces": odd_spaces,
            "em_dashes": raw.count("—"), "curly_quotes": curly,
            "straight_quotes": straight, "mixed_quote_styles": bool(curly and straight)}


def text_hygiene(raw, n_words):
    counts = {
        "double_spaces": len(re.findall(r"(?<=\S) {2,}(?=\S)", raw)),
        "double_punct": len([m for m in re.findall(r"[!?.,]{2,}", raw) if m != "..."]),
        "space_before_punct": len(re.findall(r"\S [,.;:!?](?!\S)", raw)),
        "trailing_space_lines": len(re.findall(r"[ \t]+\r?\n", raw)),
    }
    counts["per_1000_words"] = sum(counts.values()) / max(1, n_words) * 1000
    return counts


def list_and_markdown(raw, n_words):
    lines = raw.splitlines()
    list_lines = [l for l in lines if re.match(r"^\s*(?:[-*•]|\d+[.)])\s+\S", l)]
    headers = sum(1 for l in lines if re.match(r"^\s{0,3}#{1,6}\s+\S", l))
    bold = len(re.findall(r"\*\*[^*\n]+\*\*", raw))
    item_lengths = [n for n in (len(tokenize_words(l)) for l in list_lines) if n]
    return {"list_items": len(list_lines), "headers": headers, "bold": bold,
            "list_item_length_cv": _cv(item_lengths) if len(item_lengths) >= 3 else 0.0,
            "markdown_per_1000_words": (headers + bold) / max(1, n_words) * 1000}


# --------------------------------------------------------------------------
# Optional language-model perplexity
# --------------------------------------------------------------------------

def perplexity_signals(text, sentences, model_name, max_sentences=200):
    """
    Perplexity of the whole text (sliding window, so long texts are not
    truncated) and the spread of per-sentence loss. Low perplexity together
    with a low spread across sentences is the classic LLM fingerprint.

    Returns (result_dict, None) or (None, reason).
    """
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        return None, "transformers/torch not installed (pip install torch transformers)"
    try:
        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        model.eval()

        cfg = model.config
        max_len = min(getattr(cfg, "n_positions", None)
                      or getattr(cfg, "max_position_embeddings", None) or 1024, 1024)
        stride = max_len // 2
        ids = tok(text, return_tensors="pt").input_ids
        total = ids.size(1)

        nll_sum, n_scored, prev_end = 0.0, 0, 0
        with torch.no_grad():
            for begin in range(0, total, stride):
                end = min(begin + max_len, total)
                window = ids[:, begin:end]
                target = window.clone()
                target[:, : -(end - prev_end)] = -100  # score only new tokens
                n_valid = int((target[:, 1:] != -100).sum())
                if n_valid:
                    nll_sum += model(window, labels=target).loss.item() * n_valid
                    n_scored += n_valid
                prev_end = end
                if end == total:
                    break

            losses = []
            for s in sentences[:max_sentences]:
                if len(tokenize_words(s)) < 5:
                    continue
                s_ids = tok(s, return_tensors="pt").input_ids[:, :max_len]
                if s_ids.size(1) >= 2:
                    losses.append(model(s_ids, labels=s_ids).loss.item())
    except Exception as exc:  # download failure, OOM, odd tokenizer, ...
        return None, f"could not run model '{model_name}': {exc}"

    if not n_scored:
        return None, "text too short for perplexity"
    return {
        "model": model_name,
        "perplexity": math.exp(nll_sum / n_scored),
        "sentence_loss_std": statistics.pstdev(losses) if len(losses) >= 2 else None,
        "n_scored_sentences": len(losses),
    }, None


# --------------------------------------------------------------------------
# Composite scoring
# --------------------------------------------------------------------------

class _Scorer:
    def __init__(self):
        self.points = 0.0
        self.max_points = 0.0
        self.items = []

    def add(self, name, suspicion, weight, detail):
        awarded = weight * clamp01(suspicion)
        self.points += awarded
        self.max_points += weight
        self.items.append({"name": name, "awarded": awarded, "weight": weight, "detail": detail})

    def skip(self, name, reason):
        self.items.append({"name": name, "awarded": None, "weight": 0, "detail": reason})

    @property
    def score(self):
        return self.points / self.max_points * 100 if self.max_points else None


def score_text(text, lang=None, model_name=None, include_extended=False, extended_weight=0.3):
    raw = text
    text = normalize(text)
    sentences = split_sentences(text)
    tokens = tokenize_words(text)
    n_words = len(tokens)

    sls = sentence_length_stats(sentences)
    lex = lexical_diversity(tokens)
    wls = word_length_stats(tokens)
    rep3 = repeated_ngram_ratio(tokens, 3)
    rep4 = repeated_ngram_ratio(tokens, 4)
    conn = connector_hits(text)
    punct = punctuation_variety(text, sls["n_sentences"])
    detected_lang = guess_language(tokens)

    # ---- Core signals (0-1 suspicion each, higher = more AI-like) --------
    # Thresholds are sensible defaults, not calibrated ground truth: tune
    # them against labeled samples of the kind of text you actually check.
    core = _Scorer()

    if sls["n_sentences"] >= MIN_SENTENCES:
        core.add("Uniform sentence lengths (low burstiness)",
                 (0.65 - sls["cv"]) / 0.40, 25,
                 f"length_cv={sls['cv']:.2f}, burstiness={sls['burstiness']:.2f}")
    else:
        core.skip("Uniform sentence lengths (low burstiness)",
                  f"needs >= {MIN_SENTENCES} sentences")

    core.add("AI-style stock phrases / connectors", conn["per_1000_words"] / 8.0, 25,
             f"{conn['per_1000_words']:.1f} per 1000 words ({conn['count']} hits)")

    if n_words >= MIN_WORDS:
        core.add("Low lexical diversity (MATTR)", (0.72 - lex["mattr"]) / 0.15, 10,
                 f"mattr={lex['mattr']:.2f}, root_ttr={lex['root_ttr']:.2f}")
        core.add("Repeated 3-grams", (rep3 - 0.03) / 0.15, 10,
                 f"3gram={rep3:.2f}, 4gram={rep4:.2f}")
    else:
        core.skip("Low lexical diversity (MATTR)", f"needs >= {MIN_WORDS} words")
        core.skip("Repeated 3-grams", f"needs >= {MIN_WORDS} words")

    if sls["n_sentences"] >= MIN_SENTENCES:
        core.add("Low punctuation variety", (5 - punct["variety"]) / 5.0, 10,
                 f"distinct_marks={punct['variety']}, "
                 f"marks_per_sentence={punct['density']:.2f}")
    else:
        core.skip("Low punctuation variety", f"needs >= {MIN_SENTENCES} sentences")

    perplexity, perplexity_error = None, None
    if model_name:
        perplexity, perplexity_error = perplexity_signals(text, sentences, model_name)
        if perplexity:
            # Scale is tuned for GPT-2-class English models; other models and
            # languages have different typical perplexities (see readme).
            core.add("Low language-model perplexity", (60 - perplexity["perplexity"]) / 50.0, 25,
                     f"perplexity={perplexity['perplexity']:.1f} ({model_name})")
            std = perplexity["sentence_loss_std"]
            if std is not None and perplexity["n_scored_sentences"] >= 5:
                core.add("Even perplexity across sentences", (0.9 - std) / 0.5, 15,
                         f"sentence_loss_std={std:.2f} nats, "
                         f"n={perplexity['n_scored_sentences']}")
            else:
                core.skip("Even perplexity across sentences", "needs >= 5 sentences of 5+ words")
        else:
            core.skip("Low language-model perplexity", perplexity_error)

    # ---- Extended signals (informational unless --extended) --------------
    paragraphs = split_paragraphs(raw)
    pstats = paragraph_stats(paragraphs)
    special = special_characters(raw)
    hygiene = text_hygiene(raw, n_words)
    md = list_and_markdown(raw, n_words)
    ext = _Scorer()

    if pstats["n_paragraphs"] >= 3:
        ext.add("Uniform sentences-per-paragraph", (0.4 - pstats["sentences_cv"]) / 0.4, 20,
                f"cv={pstats['sentences_cv']:.2f}, paragraphs={pstats['n_paragraphs']}")
        ext.add("Uniform words-per-paragraph", (0.4 - pstats["words_cv"]) / 0.4, 20,
                f"cv={pstats['words_cv']:.2f}")
    if n_words >= 150:
        ext.add('Unusually "clean" text (no spacing slips)', (3 - hygiene["per_1000_words"]) / 3, 20,
                f"slips={hygiene['per_1000_words']:.1f} per 1000 words")
    if md["list_items"] >= 3:
        ext.add("Uniform list-item lengths", (0.35 - md["list_item_length_cv"]) / 0.35, 20,
                f"items={md['list_items']}, cv={md['list_item_length_cv']:.2f}")
    ext.add("Markdown (headers/bold) left in text", md["markdown_per_1000_words"] / 15, 10,
            f"{md['markdown_per_1000_words']:.1f} per 1000 words")
    em_per_1000 = special["em_dashes"] / max(1, n_words) * 1000
    ext.add("Heavy em-dash use", em_per_1000 / 8, 10, f"{em_per_1000:.1f} per 1000 words")
    ext.add("Invisible / non-standard space characters",
            (special["zero_width"] + special["odd_spaces"]) / 5, 10,
            f"zero_width={special['zero_width']}, odd_spaces={special['odd_spaces']}")

    # ---- Final composite --------------------------------------------------
    composite = core.score or 0.0
    if include_extended and ext.score is not None:
        w = clamp01(extended_weight)
        composite = composite * (1 - w) + ext.score * w

    if n_words < MIN_WORDS:
        verdict = "Too short to judge (score shown for reference only)"
    elif composite >= 65:
        verdict = "Likely AI-generated (or heavily AI-edited)"
    elif composite >= 40:
        verdict = "Uncertain / mixed signals"
    else:
        verdict = "Likely human-written"

    return {
        "composite_score": composite,
        "core_score": core.score,
        "extended_score": ext.score,
        "extended_included": include_extended,
        "verdict": verdict,
        "n_words": n_words,
        "n_sentences": sls["n_sentences"],
        "n_paragraphs": pstats["n_paragraphs"],
        "language": lang or detected_lang,
        "breakdown": core.items,
        "extended_breakdown": ext.items,
        "connector_hits": conn["top"],
        "raw": {
            "sentence_stats": sls,
            "lexical_diversity": lex,
            "word_length_stats": wls,
            "repeated_3gram_ratio": rep3,
            "repeated_4gram_ratio": rep4,
            "stopword_ratio": stopword_ratio(tokens, lang or detected_lang),
            "connectors": conn,
            "punctuation": punct,
            "perplexity": perplexity,
            "paragraph_stats": pstats,
            "special_characters": special,
            "text_hygiene": hygiene,
            "list_and_markdown": md,
        },
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _print_items(items):
    for it in items:
        score = "skipped" if it["awarded"] is None else f"{it['awarded']:.1f}/{it['weight']}"
        print(f"  {it['name']:<45} {score:>9}  ({it['detail']})")


def print_report(r):
    line = "=" * 78
    print(line)
    print("AI-TEXT HEURISTIC REPORT (not a definitive verdict)")
    print(line)
    print(f"Words / sentences / paragraphs : {r['n_words']} / {r['n_sentences']} / {r['n_paragraphs']}")
    print(f"Language (hint or guess)       : {r['language'] or 'unknown'}")
    print(f"\nComposite suspicion score : {r['composite_score']:.1f} / 100")
    print(f"Verdict                   : {r['verdict']}")
    if r["extended_included"] and r["extended_score"] is not None:
        print(f"  (core={r['core_score']:.1f}, extended={r['extended_score']:.1f}, blended)")

    print("\nCORE signals (higher 'awarded' = more AI-like on that axis):")
    print("-" * 78)
    _print_items(r["breakdown"])
    if r["connector_hits"]:
        print("  stock phrases found: " + ", ".join(f"'{p}' x{n}" for p, n in r["connector_hits"]))
    print("-" * 78)

    label = ("EXTENDED signals (blended into the composite)" if r["extended_included"]
             else "EXTENDED signals - informational only (pass --extended to blend in)")
    print(f"\n{label}:")
    print("-" * 78)
    _print_items(r["extended_breakdown"])
    print("-" * 78)
    print("\nThis is a heuristic aid, not proof. Short texts, skilled editing,\n"
          "non-native phrasing or an unusual personal style can push the score\n"
          "either way. Never use it alone for a decision that affects a person.")


def main():
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(
        description="Heuristic AI-generated text detector. "
                    "Author: Coman Paul-Tiberius (https://comanpaul.ro).")
    parser.add_argument("--file", help="Path to a UTF-8 text file to analyze.")
    parser.add_argument("--text", help="Raw text to analyze (quote it).")
    parser.add_argument("--lang", choices=sorted(STOPWORDS), default=None,
                        help="Language hint (only affects the informational stopword ratio).")
    parser.add_argument("--model", default=None,
                        help="Hugging Face causal LM for perplexity, e.g. 'gpt2'. "
                             "Downloaded on first use unless HF_HUB_OFFLINE=1.")
    parser.add_argument("--extended", action="store_true",
                        help="Blend the extended formatting signals into the score.")
    parser.add_argument("--extended-weight", type=float, default=0.3,
                        help="Share (0-1) of the score the extended signals get. Default 0.3.")
    parser.add_argument("--json", action="store_true", help="Print the full result as JSON.")
    args = parser.parse_args()

    if args.file:
        with open(args.file, "r", encoding="utf-8-sig") as f:
            text = f.read()
    elif args.text:
        text = args.text
    elif not sys.stdin.isatty():
        text = sys.stdin.buffer.read().decode("utf-8-sig", errors="replace")
    else:
        parser.error("Provide --file, --text, or pipe text via stdin.")

    if not 0 <= args.extended_weight <= 1:
        parser.error("--extended-weight must be between 0 and 1.")

    result = score_text(text, lang=args.lang, model_name=args.model,
                        include_extended=args.extended, extended_weight=args.extended_weight)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_report(result)
    if args.model and result["raw"]["perplexity"] is None:
        print(f"\nnote: perplexity skipped - "
              f"{next(i['detail'] for i in result['breakdown'] if 'perplexity' in i['name'])}",
              file=sys.stderr)


if __name__ == "__main__":
    main()
