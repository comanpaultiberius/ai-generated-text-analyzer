#!/usr/bin/env node
/**
 * ai_text_detector.js
 *
 * A language-agnostic (tested with Romanian + English) heuristic tool that
 * estimates how "AI-generated-like" a piece of text is, using stylometric
 * and statistical signals rather than a black-box classifier.
 *
 * IMPORTANT / HONEST LIMITATIONS
 * -------------------------------
 * There is no reliable, general-purpose way to *prove* a text was written by
 * an AI. All public detectors (including commercial ones) have real false
 * positive/negative rates, and they are demonstrably worse on:
 *   - non-native writers / translated text
 *   - short texts (< ~150 words)
 *   - heavily edited AI text or heavily "AI-polished" human text
 *   - languages the underlying signal wasn't tuned on
 *
 * This script does NOT give you a verdict of fact. It gives you a set of
 * transparent, inspectable signals plus a rough composite score, so a human
 * can make an informed judgment call. Do not use this to make high-stakes
 * decisions (e.g. academic penalties) without corroborating evidence.
 *
 * WHAT IT MEASURES
 * -----------------
 * 1. Sentence-length uniformity ("burstiness") - human writing tends to mix
 *    short and long sentences; a lot of default LLM output is more uniform.
 * 2. Lexical diversity (type-token ratio, corrected for length).
 * 3. Word-length uniformity.
 * 4. Repeated n-gram ratio - excessive repetition of 3/4-grams.
 * 5. Stopword ratio (very rough function-word density check, RO + EN lists
 *    included; extend STOPWORDS for other languages).
 * 6. Discourse-connector density - LLMs overuse certain transition/hedging
 *    phrases ("moreover", "furthermore", "it is worth noting", "în plus",
 *    "de asemenea", "este important de menționat", etc).
 * 7. Punctuation variety - human text usually has more punctuation variety
 *    (dashes, ellipses, exclamations) relative to sentence count.
 *
 * There is no built-in perplexity/local-LLM option in this Node version
 * (no bundled ML runtime) — see the bottom of the file for notes on adding
 * one via @xenova/transformers if you want that extra signal.
 *
 * USAGE
 * -----
 *   node ai_text_detector.js --file mytext.txt --lang ro
 *   node ai_text_detector.js --text "some text here" --lang en
 *   type mytext.txt | node ai_text_detector.js          (Windows)
 *   cat mytext.txt | node ai_text_detector.js            (macOS/Linux)
 *
 * No dependencies required — pure Node.js standard library.
 */

'use strict';

const fs = require('fs');

// --------------------------------------------------------------------------
// Language resources (extend freely for other languages)
// --------------------------------------------------------------------------

const STOPWORDS = {
  ro: new Set([
    'și', 'sau', 'dar', 'iar', 'însă', 'că', 'să', 'de', 'la', 'cu', 'pe',
    'un', 'o', 'in', 'în', 'din', 'pentru', 'ca', 'nu', 'se', 'este',
    'sunt', 'a', 'al', 'ai', 'ale', 'acest', 'această', 'acestor',
    'acesta', 'aceasta', 'care', 'ce', 'cum', 'unde', 'cine', 'mai',
    'foarte', 'atât', 'deci', 'astfel', 'dacă', 'fie', 'prin', 'spre',
    'peste', 'sub', 'fără', 'până', 'după', 'asupra',
  ]),
  en: new Set([
    'the', 'a', 'an', 'and', 'or', 'but', 'if', 'then', 'so', 'of',
    'to', 'in', 'on', 'at', 'for', 'with', 'by', 'as', 'is', 'are',
    'was', 'were', 'be', 'been', 'being', 'this', 'that', 'these',
    'those', 'it', 'its', 'they', 'them', 'their', 'which', 'who',
    'what', 'when', 'where', 'how', 'not', 'no', 'yes', 'very',
  ]),
};

// Phrases LLMs (esp. default-tuned assistants) overuse. Not exhaustive.
const AI_CONNECTOR_PHRASES = [
  // English
  'moreover', 'furthermore', 'additionally', 'in conclusion',
  'it is important to note', 'it is worth noting', 'overall,',
  'in summary', 'on the other hand', 'as a result', 'consequently',
  "in today's world", 'in the realm of', 'delve into', 'delving into',
  "it's important to", 'navigating the', 'unlock the', 'unleash',
  'in this article', "let's explore", 'plays a crucial role',
  'plays a vital role', 'a testament to', 'in the ever-evolving',
  'when it comes to', "it's worth mentioning", 'not only... but also',
  // Romanian
  'în plus', 'de asemenea', 'cu toate acestea', 'în concluzie',
  'este important de menționat', 'este esențial', 'un rol crucial',
  'un rol esențial', 'pe de altă parte', 'în lumea de azi',
  'în peisajul actual', 'pe măsură ce', 'haideți să explorăm',
  'merită menționat', 'nu doar... ci și', 'în cele din urmă',
  'un aspect fundamental', 'joacă un rol important',
];

const SENTENCE_SPLIT_RE = /(?<=[.!?…])\s+(?=[A-ZĂÂÎȘȚ0-9"'„])/;
const WORD_RE = /[A-Za-zĂÂÎȘȚăâîșț0-9]+(?:'[A-Za-zĂÂÎȘȚăâîșț]+)?/gu;

// --------------------------------------------------------------------------
// Tokenization helpers
// --------------------------------------------------------------------------

function splitSentences(text) {
  const trimmed = text.trim();
  if (!trimmed) return [];
  return trimmed
    .split(SENTENCE_SPLIT_RE)
    .map((p) => p.trim())
    .filter(Boolean);
}

function tokenizeWords(text) {
  const matches = text.toLowerCase().match(WORD_RE);
  return matches || [];
}

function ngrams(tokens, n) {
  const result = [];
  for (let i = 0; i + n <= tokens.length; i++) {
    result.push(tokens.slice(i, i + n).join(' '));
  }
  return result;
}

// --------------------------------------------------------------------------
// Basic stats helpers
// --------------------------------------------------------------------------

function mean(arr) {
  if (!arr.length) return 0;
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

function pstdev(arr) {
  if (arr.length < 1) return 0;
  const m = mean(arr);
  const variance = mean(arr.map((x) => (x - m) ** 2));
  return Math.sqrt(variance);
}

// --------------------------------------------------------------------------
// Feature computations
// --------------------------------------------------------------------------

function sentenceLengthStats(sentences) {
  const lengths = sentences
    .map((s) => tokenizeWords(s).length)
    .filter((n) => n > 0);

  if (lengths.length < 2) {
    return {
      mean: lengths[0] || 0,
      std: 0,
      cv: 0,
      burstiness: 0,
      nSentences: lengths.length,
    };
  }
  const m = mean(lengths);
  const std = pstdev(lengths);
  const cv = m ? std / m : 0;
  // Burstiness (Goh & Barabási style): (std - mean) / (std + mean)
  // closer to -1 => very uniform (more "machine-like"); closer to +1 => bursty/human-like
  const burstiness = std + m ? (std - m) / (std + m) : 0;
  return { mean: m, std, cv, burstiness, nSentences: lengths.length };
}

function lexicalDiversity(tokens) {
  if (!tokens.length) return { ttr: 0, rootTtr: 0 };
  const types = new Set(tokens);
  const ttr = types.size / tokens.length;
  const rootTtr = tokens.length ? types.size / Math.sqrt(tokens.length) : 0;
  return { ttr, rootTtr };
}

function wordLengthStats(tokens) {
  if (!tokens.length) return { mean: 0, std: 0, cv: 0 };
  const lengths = tokens.map((t) => t.length);
  const m = mean(lengths);
  const std = pstdev(lengths);
  const cv = m ? std / m : 0;
  return { mean: m, std, cv };
}

function repeatedNgramRatio(tokens, n = 3) {
  const grams = ngrams(tokens, n);
  if (!grams.length) return 0;
  const counts = new Map();
  for (const g of grams) counts.set(g, (counts.get(g) || 0) + 1);
  let repeated = 0;
  for (const c of counts.values()) if (c > 1) repeated += c;
  return repeated / grams.length;
}

function stopwordRatio(tokens, langHint) {
  if (!tokens.length) return 0;
  let stops;
  if (langHint && STOPWORDS[langHint]) {
    stops = STOPWORDS[langHint];
  } else {
    stops = new Set();
    Object.values(STOPWORDS).forEach((set) => set.forEach((w) => stops.add(w)));
  }
  const hits = tokens.filter((t) => stops.has(t)).length;
  return hits / tokens.length;
}

function connectorDensity(text) {
  const low = text.toLowerCase();
  let hits = 0;
  for (const phrase of AI_CONNECTOR_PHRASES) {
    hits += low.split(phrase).length - 1;
  }
  const words = Math.max(1, tokenizeWords(text).length);
  return (hits / words) * 1000;
}

function punctuationVariety(text, nSentences) {
  const marks = text.match(/[,;:\-–—()"'…!?]/g) || [];
  const variety = new Set(marks).size;
  const density = marks.length / Math.max(1, nSentences);
  return { variety, density };
}

// --------------------------------------------------------------------------
// EXTENDED / OPTIONAL SIGNALS
// These are weaker, noisier proxies than the core signals above (a clean,
// well-formatted, well-organized human document is not evidence of AI
// authorship by itself). They are computed and shown by default, but only
// folded into the composite score if --extended is passed, and even then
// at a capped minority weight. See scoreText() for how they're combined.
// --------------------------------------------------------------------------

function splitParagraphs(text) {
  return text
    .split(/\r?\n\s*\r?\n+/)
    .map((p) => p.trim())
    .filter(Boolean);
}

function paragraphStats(paragraphs) {
  if (paragraphs.length < 2) {
    return {
      nParagraphs: paragraphs.length,
      sentencesPerParagraph: { mean: 0, std: 0, cv: 0 },
      wordsPerParagraph: { mean: 0, std: 0, cv: 0 },
    };
  }
  const sentCounts = paragraphs.map((p) => splitSentences(p).length || 1);
  const wordCounts = paragraphs.map((p) => tokenizeWords(p).length);

  const sMean = mean(sentCounts);
  const sStd = pstdev(sentCounts);
  const wMean = mean(wordCounts);
  const wStd = pstdev(wordCounts);

  return {
    nParagraphs: paragraphs.length,
    sentencesPerParagraph: { mean: sMean, std: sStd, cv: sMean ? sStd / sMean : 0 },
    wordsPerParagraph: { mean: wMean, std: wStd, cv: wMean ? wStd / wMean : 0 },
  };
}

function specialCharacterAnalysis(text) {
  const nChars = Math.max(1, text.length);
  const zeroWidth = (text.match(/[\u200B-\u200D\uFEFF]/g) || []).length;
  const oddSpaces = (text.match(/[\u00A0\u1680\u2000-\u200A\u202F\u205F\u3000]/g) || []).length;
  const emDashes = (text.match(/—/g) || []).length;
  const curlyQuotes = (text.match(/[“”‘’]/g) || []).length;
  const straightQuotes = (text.match(/["']/g) || []).length;
  const mixedQuoteStyles = curlyQuotes > 0 && straightQuotes > 0;

  return {
    zeroWidthCount: zeroWidth,
    oddSpaceCount: oddSpaces,
    zeroWidthPer1000Chars: (zeroWidth / nChars) * 1000,
    oddSpacePer1000Chars: (oddSpaces / nChars) * 1000,
    emDashCount: emDashes,
    curlyQuoteCount: curlyQuotes,
    straightQuoteCount: straightQuotes,
    mixedQuoteStyles,
  };
}

function textHygiene(text, nWords) {
  const doubleSpaces = (text.match(/ {2,}/g) || []).length;
  const doublePunct = (text.match(/([!?.,]){2,}/g) || []).filter((m) => m !== '...' && m !== '…').length;
  const spaceBeforePunct = (text.match(/ [,.;:!?]/g) || []).length;
  const trailingSpaceLines = (text.match(/[ \t]+\r?\n/g) || []).length;
  const tabs = (text.match(/\t/g) || []).length;

  const imperfections = doubleSpaces + doublePunct + spaceBeforePunct + trailingSpaceLines + tabs;
  const words = Math.max(1, nWords);
  // NOTE: direction is inverted vs most signals — very LOW imperfection
  // density on a longer human-scale text is the suspicious direction
  // (real human typing/pasting tends to leave small traces).
  const imperfectionsPer1000Words = (imperfections / words) * 1000;

  return {
    doubleSpaces,
    doublePunct,
    spaceBeforePunct,
    trailingSpaceLines,
    tabs,
    imperfectionsPer1000Words,
  };
}

function listAndMarkdownStructure(text, nWords) {
  const lines = text.split(/\r?\n/);
  const bulletLines = lines.filter((l) => /^\s*[-*•]\s+\S/.test(l));
  const numberedLines = lines.filter((l) => /^\s*\d+[.)]\s+\S/.test(l));
  const listLines = [...bulletLines, ...numberedLines];

  const headerLines = lines.filter((l) => /^\s{0,3}#{1,6}\s+\S/.test(l));
  const boldMarkers = (text.match(/\*\*[^*]+\*\*/g) || []).length;

  let itemLengthCv = 0;
  if (listLines.length >= 3) {
    const lens = listLines.map((l) => tokenizeWords(l).length).filter((n) => n > 0);
    const m = mean(lens);
    const std = pstdev(lens);
    itemLengthCv = m ? std / m : 0;
  }

  const words = Math.max(1, nWords);
  return {
    bulletItems: bulletLines.length,
    numberedItems: numberedLines.length,
    totalListItems: listLines.length,
    headerCount: headerLines.length,
    boldMarkerCount: boldMarkers,
    listItemLengthCv: itemLengthCv, // low CV + enough items = suspiciously uniform list
    markdownDensityPer1000Words: ((headerLines.length + boldMarkers) / words) * 1000,
  };
}

// --------------------------------------------------------------------------
// Composite scoring
// --------------------------------------------------------------------------

function scoreText(text, langHint, options = {}) {
  const { includeExtended = false, extendedWeight = 0.3 } = options;

  const sentences = splitSentences(text);
  const tokens = tokenizeWords(text);

  let warning = null;
  if (tokens.length < 40) {
    warning =
      'Text is quite short (<40 words). Stylometric signals are unreliable ' +
      'at this length — treat any verdict here as very low confidence.';
  }

  const sls = sentenceLengthStats(sentences);
  const lex = lexicalDiversity(tokens);
  const wls = wordLengthStats(tokens);
  const rep3 = repeatedNgramRatio(tokens, 3);
  const rep4 = repeatedNgramRatio(tokens, 4);
  const stopRatio = stopwordRatio(tokens, langHint);
  const conn = connectorDensity(text);
  const punct = punctuationVariety(text, sls.nSentences || 1);

  // ---- Heuristic points system (0-100, higher = more "AI-like") -------
  // Each sub-score is intentionally simple & inspectable, not a trained
  // classifier. Tune thresholds against your own labeled samples if you
  // can — these are reasonable defaults, not calibrated ground truth.
  let points = 0;
  let maxPoints = 0;
  const breakdown = [];

  function add(name, conditionValue, weight, detail) {
    maxPoints += weight;
    const awarded = weight * conditionValue; // conditionValue in [0,1]
    points += awarded;
    breakdown.push({ name, awarded, weight, detail });
  }

  const clamp01 = (x) => Math.max(0, Math.min(1, x));

  // Low burstiness (uniform sentence length) -> more AI-like
  const b = sls.burstiness;
  const burstSuspicion = clamp01((0.3 - b) / (0.3 + 1.0));
  add(
    'Low sentence-length variety (burstiness)',
    burstSuspicion,
    25,
    `burstiness=${b.toFixed(2)} (near -1 = very uniform, near +1 = bursty/human-like)`
  );

  // Low lexical diversity (root TTR) -> more AI-like
  const rttr = lex.rootTtr;
  const lexSuspicion = clamp01((6.0 - rttr) / 4.0);
  add(
    'Low lexical diversity (root TTR)',
    lexSuspicion,
    15,
    `root_ttr=${rttr.toFixed(2)}, raw_ttr=${lex.ttr.toFixed(2)}`
  );

  // Low word-length variability -> more AI-like
  const wcv = wls.cv;
  const wlenSuspicion = clamp01((0.55 - wcv) / 0.55);
  add('Uniform word lengths', wlenSuspicion, 10, `word_length_cv=${wcv.toFixed(2)}`);

  // Repetition of 3/4-grams beyond normal
  const repSuspicion = clamp01((rep3 - 0.05) / 0.2);
  add(
    'Repeated 3-gram ratio',
    repSuspicion,
    10,
    `repeated_3gram_ratio=${rep3.toFixed(2)}, repeated_4gram_ratio=${rep4.toFixed(2)}`
  );

  // AI-connector phrase density
  const connSuspicion = clamp01(conn / 8.0); // 8+ hits/1000 words = strong
  add(
    "AI-style discourse connectors ('moreover', 'în plus', etc.)",
    connSuspicion,
    25,
    `density=${conn.toFixed(2)} per 1000 words`
  );

  // Punctuation variety - low variety/density -> more AI-like
  const pv = punct.variety;
  const punctSuspicion = clamp01((5 - pv) / 5.0);
  add(
    'Low punctuation variety',
    punctSuspicion,
    10,
    `distinct_marks=${pv}, marks_per_sentence=${punct.density.toFixed(2)}`
  );

  const coreComposite = maxPoints ? (points / maxPoints) * 100 : 0;

  // ---- Extended / optional signals (own category, own sub-score) ------
  const paragraphs = splitParagraphs(text);
  const pStats = paragraphStats(paragraphs);
  const special = specialCharacterAnalysis(text);
  const hygiene = textHygiene(text, tokens.length);
  const listInfo = listAndMarkdownStructure(text, tokens.length);

  let extPoints = 0;
  let extMaxPoints = 0;
  const extendedBreakdown = [];

  function addExt(name, conditionValue, weight, detail) {
    extMaxPoints += weight;
    const awarded = weight * conditionValue;
    extPoints += awarded;
    extendedBreakdown.push({ name, awarded, weight, detail });
  }

  // Only meaningful with >=3 paragraphs; otherwise skip (weight 0 contribution)
  if (pStats.nParagraphs >= 3) {
    const pCv = pStats.sentencesPerParagraph.cv;
    const paraSuspicion = clamp01((0.4 - pCv) / 0.4);
    addExt(
      'Uniform sentences-per-paragraph',
      paraSuspicion,
      20,
      `cv=${pCv.toFixed(2)}, n_paragraphs=${pStats.nParagraphs}`
    );

    const wCv = pStats.wordsPerParagraph.cv;
    const wParaSuspicion = clamp01((0.4 - wCv) / 0.4);
    addExt(
      'Uniform words-per-paragraph',
      wParaSuspicion,
      20,
      `cv=${wCv.toFixed(2)}`
    );
  }

  // "Too clean" text — direction inverted: very low imperfection rate on a
  // long-enough text is the suspicious direction. Only meaningful past ~150 words.
  if (tokens.length >= 150) {
    const hygieneSuspicion = clamp01((3 - hygiene.imperfectionsPer1000Words) / 3);
    addExt(
      'Unusually "clean" formatting (few typos/spacing slips)',
      hygieneSuspicion,
      20,
      `imperfections_per_1000_words=${hygiene.imperfectionsPer1000Words.toFixed(2)}`
    );
  }

  // Uniform list-item lengths (only if there's an actual list to judge)
  if (listInfo.totalListItems >= 3) {
    const listSuspicion = clamp01((0.35 - listInfo.listItemLengthCv) / 0.35);
    addExt(
      'Suspiciously uniform list-item lengths',
      listSuspicion,
      20,
      `n_items=${listInfo.totalListItems}, length_cv=${listInfo.listItemLengthCv.toFixed(2)}`
    );
  }

  // Markdown density (headers/bold) in what looks like prose — weak signal,
  // mostly useful for catching un-cleaned chatbot copy-paste.
  const mdSuspicion = clamp01(listInfo.markdownDensityPer1000Words / 15);
  addExt(
    'Markdown formatting present (headers/bold) in plain text',
    mdSuspicion,
    10,
    `density=${listInfo.markdownDensityPer1000Words.toFixed(2)} per 1000 words`
  );

  // Invisible/odd unicode characters — informational, small weight; mainly
  // useful for catching copy-pasted or watermarked/obfuscated AI output.
  const invisSuspicion = clamp01((special.zeroWidthCount + special.oddSpaceCount) / 5);
  addExt(
    'Invisible or non-standard unicode spacing characters',
    invisSuspicion,
    10,
    `zero_width=${special.zeroWidthCount}, odd_spaces=${special.oddSpaceCount}`
  );

  const extendedComposite = extMaxPoints ? (extPoints / extMaxPoints) * 100 : null;

  // ---- Final composite ---------------------------------------------------
  // Extended signals are OFF by default. When enabled, they're blended in
  // at a capped minority weight so a handful of weak/noisy signals can't
  // outvote the stronger core signals (see conversation: avoiding dilution).
  let composite = coreComposite;
  if (includeExtended && extendedComposite !== null) {
    const w = clamp01(extendedWeight);
    composite = coreComposite * (1 - w) + extendedComposite * w;
  }

  let verdict;
  if (composite >= 65) verdict = 'Likely AI-generated (or heavily AI-edited)';
  else if (composite >= 40) verdict = 'Uncertain / mixed signals';
  else verdict = 'Likely human-written';

  return {
    compositeScore: composite,
    coreCompositeScore: coreComposite,
    extendedCompositeScore: extendedComposite,
    extendedIncluded: includeExtended,
    verdict,
    warning,
    nWords: tokens.length,
    nSentences: sls.nSentences,
    nParagraphs: pStats.nParagraphs,
    breakdown,
    extendedBreakdown,
    raw: {
      sentenceStats: sls,
      lexicalDiversity: lex,
      wordLengthStats: wls,
      repeated3gramRatio: rep3,
      repeated4gramRatio: rep4,
      stopwordRatio: stopRatio,
      connectorDensity: conn,
      punctuation: punct,
      paragraphStats: pStats,
      specialCharacters: special,
      textHygiene: hygiene,
      listAndMarkdown: listInfo,
    },
  };
}

// --------------------------------------------------------------------------
// CLI
// --------------------------------------------------------------------------

function printBreakdown(items) {
  for (const { name, awarded, weight, detail } of items) {
    const namePadded = name.padEnd(55);
    const scorePadded = `${awarded.toFixed(1)}/${weight}`.padEnd(9);
    console.log(`  ${namePadded} ${scorePadded} (${detail})`);
  }
}

function printReport(result) {
  const line = '='.repeat(70);
  console.log(line);
  console.log('AI-TEXT HEURISTIC REPORT (not a definitive verdict)');
  console.log(line);
  console.log(`Words analyzed      : ${result.nWords}`);
  console.log(`Sentences analyzed  : ${result.nSentences}`);
  console.log(`Paragraphs analyzed : ${result.nParagraphs}`);
  if (result.warning) {
    console.log(`\n⚠  ${result.warning}`);
  }

  console.log(`\nComposite suspicion score : ${result.compositeScore.toFixed(1)} / 100`);
  console.log(`Verdict                   : ${result.verdict}`);
  if (result.extendedIncluded) {
    console.log(
      `  (core=${result.coreCompositeScore.toFixed(1)}, extended=${
        result.extendedCompositeScore === null ? 'n/a' : result.extendedCompositeScore.toFixed(1)
      }, blended per --extended-weight)`
    );
  }

  console.log("\nCORE signals (higher 'awarded' = more AI-like on that axis):");
  console.log('-'.repeat(70));
  printBreakdown(result.breakdown);
  console.log('-'.repeat(70));

  if (result.extendedBreakdown.length) {
    const label = result.extendedIncluded
      ? 'EXTENDED signals (included in composite above)'
      : 'EXTENDED signals — informational only, NOT included in composite\n' +
        '(these are weaker/noisier proxies; pass --extended to blend them in)';
    console.log(`\n${label}:`);
    console.log('-'.repeat(70));
    printBreakdown(result.extendedBreakdown);
    console.log('-'.repeat(70));
  }

  console.log(
    '\nRemember: this is a heuristic aid, not proof. Short texts, skilled\n' +
      'editing, non-native phrasing, or unusual personal style can all\n' +
      'push the score in either direction. Use judgment, not automation,\n' +
      'for any decision that affects a person.'
  );
}

function parseArgs(argv) {
  const args = { file: null, text: null, lang: null, extended: false, extendedWeight: 0.3 };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--file') args.file = argv[++i];
    else if (a === '--text') args.text = argv[++i];
    else if (a === '--lang') args.lang = argv[++i];
    else if (a === '--extended') args.extended = true;
    else if (a === '--extended-weight') args.extendedWeight = parseFloat(argv[++i]);
    else if (a === '--help' || a === '-h') args.help = true;
  }
  return args;
}

function readStdin() {
  try {
    return fs.readFileSync(0, 'utf-8');
  } catch (e) {
    return '';
  }
}

function main() {
  const args = parseArgs(process.argv.slice(2));

  if (args.help) {
    console.log(
      'Usage:\n' +
        '  node ai_text_detector.js --file mytext.txt [--lang ro|en]\n' +
        '  node ai_text_detector.js --text "some text" [--lang ro|en]\n' +
        '  cat mytext.txt | node ai_text_detector.js   (or "type" on Windows)\n' +
        '\n' +
        'Optional extended (structural/formatting) signals:\n' +
        '  --extended                Blend extended signals into the composite score.\n' +
        '                            Without this flag they are still computed and shown,\n' +
        '                            just not counted in the score (see design notes at\n' +
        '                            the top of this file for why).\n' +
        '  --extended-weight 0.3     Max share (0-1) the extended category can contribute\n' +
        '                            when --extended is on. Default 0.3 (30%).\n'
    );
    process.exit(0);
  }

  let text;
  if (args.file) {
    text = fs.readFileSync(args.file, 'utf-8');
  } else if (args.text) {
    text = args.text;
  } else if (!process.stdin.isTTY) {
    text = readStdin();
  } else {
    console.error('Provide --file, --text, or pipe text via stdin. Use --help for usage.');
    process.exit(1);
    return;
  }

  const result = scoreText(text, args.lang, {
    includeExtended: args.extended,
    extendedWeight: args.extendedWeight,
  });
  printReport(result);
}

if (require.main === module) {
  main();
}

module.exports = { scoreText, tokenizeWords, splitSentences };
