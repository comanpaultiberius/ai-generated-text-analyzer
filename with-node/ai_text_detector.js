#!/usr/bin/env node
/**
 * ai_text_detector.js - heuristic AI-generated text analyzer (Node.js edition).
 *
 * Author: Coman Paul-Tiberius - https://comanpaul.ro
 *
 * Same stylometric signals as the Python edition, without the optional
 * language-model perplexity (no ML runtime here). No dependencies.
 * It is a heuristic aid, not proof. See readme.md for details.
 *
 *     node ai_text_detector.js --file mytext.txt
 *     node ai_text_detector.js --file mytext.txt --extended --json
 */

'use strict';

const fs = require('fs');

// --------------------------------------------------------------------------
// Language resources (extend freely; keep in sync with the Python version)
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

// Phrases default-tuned assistants overuse. Matched case-insensitively, on
// whole words, after normalizing apostrophes and Romanian cedilla letters.
const AI_PHRASES = [
    // English
    'moreover', 'furthermore', 'additionally', 'in conclusion', 'in summary',
    'to summarize', 'overall,', 'ultimately,', 'in essence',
    'it is important to note', "it's important to note", 'it is worth noting',
    "it's worth noting", "it's worth mentioning", 'it is crucial to',
    "it's crucial to", 'plays a crucial role', 'plays a vital role',
    'plays a pivotal role', 'a testament to', "in today's world",
    "in today's fast-paced", "in today's digital", 'in the realm of',
    'in the ever-evolving', 'ever-evolving landscape', 'rapidly evolving',
    'delve into', 'delves into', 'delving into', 'navigating the',
    'navigate the complexities', 'unlock the', 'unlock new', 'unleash',
    'harness the power', 'rich tapestry', 'a tapestry of', 'embark on',
    'seamlessly', 'fostering', 'underscores the', 'highlights the importance',
    'a myriad of', 'multifaceted', 'intricate', 'pivotal', 'paramount',
    'cutting-edge', 'game-changer', "let's explore", "let's dive",
    'a deep dive', 'in this article', "whether you're", 'when it comes to',
    'on the other hand', 'as a result', 'consequently', 'by leveraging',
    'stakeholders alike', 'valuable insights',
    // Romanian
    'în plus', 'de asemenea', 'cu toate acestea', 'în concluzie',
    'în rezumat', 'este important de menționat', 'este important de reținut',
    'este esențial', 'este crucial', 'un rol crucial', 'un rol esențial',
    'un rol vital', 'pe de altă parte', 'în lumea de azi',
    'în lumea de astăzi', 'în era digitală', 'în peisajul actual',
    'pe măsură ce', 'haideți să explorăm', 'merită menționat',
    'în cele din urmă', 'un aspect fundamental', 'joacă un rol important',
    'o gamă largă de', 'o multitudine de', 'în continuă evoluție',
    'fără îndoială', 'nu în ultimul rând',
];

// JS \b is ASCII-only even with the u flag, so use Unicode-aware lookarounds.
const NW_BEFORE = '(?<![\\p{L}\\p{M}\\p{N}_])';
const NW_AFTER = '(?![\\p{L}\\p{M}\\p{N}_])';

// Constructions that span arbitrary words ("not only X but also Y").
const AI_PATTERNS = [
    `not only${NW_AFTER}[^.!?]{1,80}?${NW_BEFORE}but also`,
    `nu doar${NW_AFTER}[^.!?]{1,80}?${NW_BEFORE}ci și`,
    `nu numai${NW_AFTER}[^.!?]{1,80}?${NW_BEFORE}ci și`,
    `it'?s not just${NW_AFTER}[^.!?]{1,60}?${NW_BEFORE}it'?s`,
];

const escapeRe = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

const AI_PHRASE_RE = new RegExp(
    [...AI_PHRASES]
        .sort((a, b) => b.length - a.length)
        .map((p) => `${NW_BEFORE}${escapeRe(p)}${NW_AFTER}`)
        .concat(AI_PATTERNS)
        .join('|'),
    'giu'
);

const WORD_RE = /[\p{L}\p{M}\p{N}]+(?:'[\p{L}\p{M}\p{N}]+)*/gu;
const SENTENCE_END_RE = /(?<=[.!?…])["')\]”’»]*\s+/u;
const LIST_OR_HEADING_RE = /^\s*(?:[-*•]|\d+[.)]|#{1,6})\s+/;
const PUNCT_RE = /[,;:–—()"…!?]|(?<=\s)-(?=\s)/g;

// Minimums below which a signal is skipped instead of guessed.
const MIN_SENTENCES = 3;
const MIN_WORDS = 40;
const MATTR_WINDOW = 50;

// --------------------------------------------------------------------------
// Normalization, tokenization & stats helpers
// --------------------------------------------------------------------------

function normalize(text) {
    // NFC, Romanian cedilla -> comma-below letters, curly -> straight apostrophes.
    return text
        .normalize('NFC')
        .replace(/ş/g, 'ș').replace(/ţ/g, 'ț')
        .replace(/Ş/g, 'Ș').replace(/Ţ/g, 'Ț')
        .replace(/[’‘]/g, "'");
}

function tokenizeWords(text) {
    return text.toLowerCase().match(WORD_RE) || [];
}

function splitParagraphs(text) {
    return text.split(/\r?\n\s*\r?\n+/).map((p) => p.trim()).filter(Boolean);
}

function startsLowercase(fragment) {
    const m = fragment.match(/[\p{L}\p{N}]/u);
    return Boolean(m) && /\p{Ll}/u.test(m[0]);
}

/**
 * Sentence split that works for any script: break after . ! ? … unless the
 * next fragment starts lowercase (abbreviations, "e.g. this"). Paragraphs,
 * list items and headings are always separate units, but wrapped prose
 * lines inside one paragraph are joined back together.
 */
function splitSentences(text) {
    const sentences = [];
    for (const para of splitParagraphs(text)) {
        const lines = para.split(/\r?\n/);
        const blocks = lines.some((l) => LIST_OR_HEADING_RE.test(l))
            ? lines.map((l) => l.trim()).filter(Boolean)
            : [lines.map((l) => l.trim()).join(' ')];
        for (const block of blocks) {
            const merged = [];
            for (let part of block.split(SENTENCE_END_RE)) {
                part = part.trim();
                if (!part) continue;
                if (merged.length && startsLowercase(part)) merged[merged.length - 1] += ` ${part}`;
                else merged.push(part);
            }
            sentences.push(...merged);
        }
    }
    return sentences;
}

function ngrams(tokens, n) {
    const out = [];
    for (let i = 0; i + n <= tokens.length; i++) out.push(tokens.slice(i, i + n).join(' '));
    return out;
}

const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0);
const pstdev = (a) => {
    if (!a.length) return 0;
    const m = mean(a);
    return Math.sqrt(mean(a.map((x) => (x - m) ** 2)));
};
const cv = (a) => (a.length < 2 || !mean(a) ? 0 : pstdev(a) / mean(a));
const clamp01 = (x) => Math.max(0, Math.min(1, x));
const count = (text, re) => (text.match(re) || []).length;

// --------------------------------------------------------------------------
// Core feature computations
// --------------------------------------------------------------------------

function sentenceLengthStats(sentences) {
    const lengths = sentences.map((s) => tokenizeWords(s).length).filter((n) => n > 0);
    if (!lengths.length) return { mean: 0, std: 0, cv: 0, burstiness: 0, nSentences: 0 };
    const m = mean(lengths);
    const std = pstdev(lengths);
    // Burstiness (Goh & Barabási): -1 = perfectly regular, +1 = very bursty.
    const burstiness = std + m ? (std - m) / (std + m) : 0;
    return { mean: m, std, cv: m ? std / m : 0, burstiness, nSentences: lengths.length };
}

function lexicalDiversity(tokens) {
    // Raw TTR, root TTR and MATTR (moving-average TTR, length-independent).
    if (!tokens.length) return { ttr: 0, rootTtr: 0, mattr: 0 };
    const types = new Set(tokens).size;
    let mattr;
    if (tokens.length <= MATTR_WINDOW) {
        mattr = types / tokens.length;
    } else {
        const window = new Map();
        for (const t of tokens.slice(0, MATTR_WINDOW)) window.set(t, (window.get(t) || 0) + 1);
        const ratios = [window.size / MATTR_WINDOW];
        for (let i = MATTR_WINDOW; i < tokens.length; i++) {
            const old = tokens[i - MATTR_WINDOW];
            if (window.get(old) === 1) window.delete(old);
            else window.set(old, window.get(old) - 1);
            window.set(tokens[i], (window.get(tokens[i]) || 0) + 1);
            ratios.push(window.size / MATTR_WINDOW);
        }
        mattr = mean(ratios);
    }
    return { ttr: types / tokens.length, rootTtr: types / Math.sqrt(tokens.length), mattr };
}

function wordLengthStats(tokens) {
    const lengths = tokens.map((t) => t.length);
    return { mean: mean(lengths), std: pstdev(lengths), cv: cv(lengths) };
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

function stopwordRatio(tokens, lang) {
    if (!tokens.length) return 0;
    const stops = STOPWORDS[lang] || new Set(Object.values(STOPWORDS).flatMap((s) => [...s]));
    return tokens.filter((t) => stops.has(t)).length / tokens.length;
}

function guessLanguage(tokens) {
    let best = null;
    let bestHits = 0;
    for (const [lang, words] of Object.entries(STOPWORDS)) {
        const hits = tokens.filter((t) => words.has(t)).length;
        if (hits > bestHits) [best, bestHits] = [lang, hits];
    }
    return best;
}

function connectorHits(text) {
    const found = new Map();
    for (const m of text.matchAll(AI_PHRASE_RE)) {
        const key = m[0].toLowerCase();
        found.set(key, (found.get(key) || 0) + 1);
    }
    const total = [...found.values()].reduce((a, b) => a + b, 0);
    const words = Math.max(1, tokenizeWords(text).length);
    const top = [...found.entries()].sort((a, b) => b[1] - a[1]).slice(0, 8);
    return { per1000Words: (total / words) * 1000, count: total, top };
}

function punctuationVariety(text, nSentences) {
    // Apostrophes and in-word hyphens are spelling, not punctuation choices.
    const marks = text.match(PUNCT_RE) || [];
    return { variety: new Set(marks).size, density: marks.length / Math.max(1, nSentences) };
}

// --------------------------------------------------------------------------
// Extended (weaker, formatting-level) signals
// --------------------------------------------------------------------------

function paragraphStats(paragraphs) {
    if (paragraphs.length < 2) return { nParagraphs: paragraphs.length, sentencesCv: 0, wordsCv: 0 };
    return {
        nParagraphs: paragraphs.length,
        sentencesCv: cv(paragraphs.map((p) => splitSentences(p).length || 1)),
        wordsCv: cv(paragraphs.map((p) => tokenizeWords(p).length)),
    };
}

function specialCharacters(raw) {
    const curly = count(raw, /[“”‘’]/g);
    const straight = count(raw, /["']/g);
    return {
        zeroWidth: count(raw, /[​-‍⁠﻿]/g),
        oddSpaces: count(raw, /[   -   　]/g),
        emDashes: count(raw, /—/g),
        curlyQuotes: curly,
        straightQuotes: straight,
        mixedQuoteStyles: curly > 0 && straight > 0,
    };
}

function textHygiene(raw, nWords) {
    const h = {
        doubleSpaces: count(raw, /(?<=\S) {2,}(?=\S)/g),
        doublePunct: (raw.match(/[!?.,]{2,}/g) || []).filter((m) => m !== '...').length,
        spaceBeforePunct: count(raw, /\S [,.;:!?](?!\S)/g),
        trailingSpaceLines: count(raw, /[ \t]+\r?\n/g),
    };
    const slips = Object.values(h).reduce((a, b) => a + b, 0);
    h.per1000Words = (slips / Math.max(1, nWords)) * 1000;
    return h;
}

function listAndMarkdown(raw, nWords) {
    const lines = raw.split(/\r?\n/);
    const listLines = lines.filter((l) => /^\s*(?:[-*•]|\d+[.)])\s+\S/.test(l));
    const headers = lines.filter((l) => /^\s{0,3}#{1,6}\s+\S/.test(l)).length;
    const bold = count(raw, /\*\*[^*\n]+\*\*/g);
    const itemLengths = listLines.map((l) => tokenizeWords(l).length).filter((n) => n > 0);
    return {
        listItems: listLines.length,
        headers,
        bold,
        listItemLengthCv: itemLengths.length >= 3 ? cv(itemLengths) : 0,
        markdownPer1000Words: ((headers + bold) / Math.max(1, nWords)) * 1000,
    };
}

// --------------------------------------------------------------------------
// Composite scoring
// --------------------------------------------------------------------------

function makeScorer() {
    const s = {
        points: 0,
        maxPoints: 0,
        items: [],
        add(name, suspicion, weight, detail) {
            const awarded = weight * clamp01(suspicion);
            s.points += awarded;
            s.maxPoints += weight;
            s.items.push({ name, awarded, weight, detail });
        },
        skip(name, reason) {
            s.items.push({ name, awarded: null, weight: 0, detail: reason });
        },
        score() {
            return s.maxPoints ? (s.points / s.maxPoints) * 100 : null;
        },
    };
    return s;
}

function scoreText(input, lang = null, options = {}) {
    const { includeExtended = false, extendedWeight = 0.3 } = options;
    const raw = input;
    const text = normalize(input);
    const sentences = splitSentences(text);
    const tokens = tokenizeWords(text);
    const nWords = tokens.length;

    const sls = sentenceLengthStats(sentences);
    const lex = lexicalDiversity(tokens);
    const wls = wordLengthStats(tokens);
    const rep3 = repeatedNgramRatio(tokens, 3);
    const rep4 = repeatedNgramRatio(tokens, 4);
    const conn = connectorHits(text);
    const punct = punctuationVariety(text, sls.nSentences);
    const detectedLang = guessLanguage(tokens);

    // ---- Core signals (0-1 suspicion each, higher = more AI-like) --------
    // Thresholds are sensible defaults, not calibrated ground truth: tune
    // them against labeled samples of the kind of text you actually check.
    const core = makeScorer();
    const enoughSentences = sls.nSentences >= MIN_SENTENCES;
    const enoughWords = nWords >= MIN_WORDS;

    if (enoughSentences) {
        core.add('Uniform sentence lengths (low burstiness)', (0.65 - sls.cv) / 0.4, 25,
            `length_cv=${sls.cv.toFixed(2)}, burstiness=${sls.burstiness.toFixed(2)}`);
    } else {
        core.skip('Uniform sentence lengths (low burstiness)', `needs >= ${MIN_SENTENCES} sentences`);
    }

    core.add('AI-style stock phrases / connectors', conn.per1000Words / 8, 25,
        `${conn.per1000Words.toFixed(1)} per 1000 words (${conn.count} hits)`);

    if (enoughWords) {
        core.add('Low lexical diversity (MATTR)', (0.72 - lex.mattr) / 0.15, 10,
            `mattr=${lex.mattr.toFixed(2)}, root_ttr=${lex.rootTtr.toFixed(2)}`);
        core.add('Repeated 3-grams', (rep3 - 0.03) / 0.15, 10,
            `3gram=${rep3.toFixed(2)}, 4gram=${rep4.toFixed(2)}`);
    } else {
        core.skip('Low lexical diversity (MATTR)', `needs >= ${MIN_WORDS} words`);
        core.skip('Repeated 3-grams', `needs >= ${MIN_WORDS} words`);
    }

    if (enoughSentences) {
        core.add('Low punctuation variety', (5 - punct.variety) / 5, 10,
            `distinct_marks=${punct.variety}, marks_per_sentence=${punct.density.toFixed(2)}`);
    } else {
        core.skip('Low punctuation variety', `needs >= ${MIN_SENTENCES} sentences`);
    }

    // ---- Extended signals (informational unless --extended) --------------
    const pStats = paragraphStats(splitParagraphs(raw));
    const special = specialCharacters(raw);
    const hygiene = textHygiene(raw, nWords);
    const md = listAndMarkdown(raw, nWords);
    const ext = makeScorer();

    if (pStats.nParagraphs >= 3) {
        ext.add('Uniform sentences-per-paragraph', (0.4 - pStats.sentencesCv) / 0.4, 20,
            `cv=${pStats.sentencesCv.toFixed(2)}, paragraphs=${pStats.nParagraphs}`);
        ext.add('Uniform words-per-paragraph', (0.4 - pStats.wordsCv) / 0.4, 20,
            `cv=${pStats.wordsCv.toFixed(2)}`);
    }
    if (nWords >= 150) {
        ext.add('Unusually "clean" text (no spacing slips)', (3 - hygiene.per1000Words) / 3, 20,
            `slips=${hygiene.per1000Words.toFixed(1)} per 1000 words`);
    }
    if (md.listItems >= 3) {
        ext.add('Uniform list-item lengths', (0.35 - md.listItemLengthCv) / 0.35, 20,
            `items=${md.listItems}, cv=${md.listItemLengthCv.toFixed(2)}`);
    }
    ext.add('Markdown (headers/bold) left in text', md.markdownPer1000Words / 15, 10,
        `${md.markdownPer1000Words.toFixed(1)} per 1000 words`);
    const emPer1000 = (special.emDashes / Math.max(1, nWords)) * 1000;
    ext.add('Heavy em-dash use', emPer1000 / 8, 10, `${emPer1000.toFixed(1)} per 1000 words`);
    ext.add('Invisible / non-standard space characters', (special.zeroWidth + special.oddSpaces) / 5, 10,
        `zero_width=${special.zeroWidth}, odd_spaces=${special.oddSpaces}`);

    // ---- Final composite --------------------------------------------------
    const coreScore = core.score();
    const extScore = ext.score();
    let composite = coreScore || 0;
    if (includeExtended && extScore !== null) {
        const w = clamp01(extendedWeight);
        composite = composite * (1 - w) + extScore * w;
    }

    let verdict;
    if (nWords < MIN_WORDS) verdict = 'Too short to judge (score shown for reference only)';
    else if (composite >= 65) verdict = 'Likely AI-generated (or heavily AI-edited)';
    else if (composite >= 40) verdict = 'Uncertain / mixed signals';
    else verdict = 'Likely human-written';

    return {
        compositeScore: composite,
        coreScore,
        extendedScore: extScore,
        extendedIncluded: includeExtended,
        verdict,
        nWords,
        nSentences: sls.nSentences,
        nParagraphs: pStats.nParagraphs,
        language: lang || detectedLang,
        breakdown: core.items,
        extendedBreakdown: ext.items,
        connectorHits: conn.top,
        raw: {
            sentenceStats: sls,
            lexicalDiversity: lex,
            wordLengthStats: wls,
            repeated3gramRatio: rep3,
            repeated4gramRatio: rep4,
            stopwordRatio: stopwordRatio(tokens, lang || detectedLang),
            connectors: conn,
            punctuation: punct,
            paragraphStats: pStats,
            specialCharacters: special,
            textHygiene: hygiene,
            listAndMarkdown: md,
        },
    };
}

// --------------------------------------------------------------------------
// CLI
// --------------------------------------------------------------------------

function printItems(items) {
    for (const { name, awarded, weight, detail } of items) {
        const score = awarded === null ? 'skipped' : `${awarded.toFixed(1)}/${weight}`;
        console.log(`  ${name.padEnd(45)} ${score.padStart(9)}  (${detail})`);
    }
}

function printReport(r) {
    const line = '='.repeat(78);
    const rule = '-'.repeat(78);
    console.log(line);
    console.log('AI-TEXT HEURISTIC REPORT (not a definitive verdict)');
    console.log(line);
    console.log(`Words / sentences / paragraphs : ${r.nWords} / ${r.nSentences} / ${r.nParagraphs}`);
    console.log(`Language (hint or guess)       : ${r.language || 'unknown'}`);
    console.log(`\nComposite suspicion score : ${r.compositeScore.toFixed(1)} / 100`);
    console.log(`Verdict                   : ${r.verdict}`);
    if (r.extendedIncluded && r.extendedScore !== null) {
        console.log(`  (core=${r.coreScore.toFixed(1)}, extended=${r.extendedScore.toFixed(1)}, blended)`);
    }

    console.log("\nCORE signals (higher 'awarded' = more AI-like on that axis):");
    console.log(rule);
    printItems(r.breakdown);
    if (r.connectorHits.length) {
        console.log(`  stock phrases found: ${r.connectorHits.map(([p, n]) => `'${p}' x${n}`).join(', ')}`);
    }
    console.log(rule);

    console.log(r.extendedIncluded
        ? '\nEXTENDED signals (blended into the composite):'
        : '\nEXTENDED signals - informational only (pass --extended to blend in):');
    console.log(rule);
    printItems(r.extendedBreakdown);
    console.log(rule);
    console.log(
        '\nThis is a heuristic aid, not proof. Short texts, skilled editing,\n' +
        'non-native phrasing or an unusual personal style can push the score\n' +
        'either way. Never use it alone for a decision that affects a person.'
    );
}

const HELP = `Heuristic AI-generated text detector (Node.js edition).
Author: Coman Paul-Tiberius (https://comanpaul.ro)

Usage:
  node ai_text_detector.js --file mytext.txt
  node ai_text_detector.js --text "some text"
  cat mytext.txt | node ai_text_detector.js        (Get-Content / type on Windows)

Options:
  --file PATH             UTF-8 text file to analyze.
  --text TEXT             Raw text to analyze (quote it).
  --lang ro|en            Language hint (only affects the informational stopword ratio).
  --extended              Blend the extended formatting signals into the score.
  --extended-weight W     Share (0-1) of the score the extended signals get. Default 0.3.
  --json                  Print the full result as JSON.
  -h, --help              Show this help.
`;

function fail(message) {
    console.error(`error: ${message}\nUse --help for usage.`);
    process.exit(2);
}

function parseArgs(argv) {
    const args = { file: null, text: null, lang: null, extended: false, extendedWeight: 0.3, json: false };
    const value = (i, flag) => {
        if (i >= argv.length || argv[i].startsWith('--')) fail(`${flag} needs a value`);
        return argv[i];
    };
    for (let i = 0; i < argv.length; i++) {
        const a = argv[i];
        if (a === '--file') args.file = value(++i, a);
        else if (a === '--text') args.text = value(++i, a);
        else if (a === '--lang') args.lang = value(++i, a);
        else if (a === '--extended') args.extended = true;
        else if (a === '--extended-weight') args.extendedWeight = Number(value(++i, a));
        else if (a === '--json') args.json = true;
        else if (a === '--help' || a === '-h') args.help = true;
        else fail(`unknown argument '${a}'`);
    }
    if (args.lang && !STOPWORDS[args.lang]) fail(`--lang must be one of: ${Object.keys(STOPWORDS).join(', ')}`);
    if (!(args.extendedWeight >= 0 && args.extendedWeight <= 1)) fail('--extended-weight must be between 0 and 1');
    return args;
}

function main() {
    const args = parseArgs(process.argv.slice(2));
    if (args.help) {
        console.log(HELP);
        return;
    }

    let text;
    if (args.file) text = fs.readFileSync(args.file, 'utf-8');
    else if (args.text) text = args.text;
    else if (!process.stdin.isTTY) text = fs.readFileSync(0, 'utf-8');
    else fail('provide --file, --text, or pipe text via stdin');
    text = text.replace(/^﻿/, '');

    const result = scoreText(text, args.lang, {
        includeExtended: args.extended,
        extendedWeight: args.extendedWeight,
    });
    if (args.json) console.log(JSON.stringify(result, null, 2));
    else printReport(result);
}

if (require.main === module) {
    main();
}

module.exports = { scoreText, tokenizeWords, splitSentences, normalize };
