# AI-Generated Text Analyzer

A heuristic tool that estimates how "AI-generated-like" a text is, using
transparent stylometric signals instead of a black-box classifier. Tuned
and tested on English and Romanian; the tokenizer handles any language
written in a letter-based script, but the stock-phrase list only covers
those two.

**Author:** Coman Paul-Tiberius — [comanpaul.ro](https://comanpaul.ro)

There are two editions with the same core logic and identical scores:

| | Node.js (`with-node/`) | Python (`with-python/`) |
|---|---|---|
| Dependencies | none (Node 16+) | none for the core (Python 3.8+) |
| Stylometric + extended signals | yes | yes |
| Language-model perplexity (`--model`) | no | yes, optional (`torch` + `transformers`) |
| JSON output (`--json`) | yes | yes |

Use Node for a quick, zero-install check. Use Python when you want the
perplexity signals, which are the strongest ones available here.

## Limitations — read this first

No tool can *prove* a text was written by AI. Every detector, commercial
ones included, has real false-positive and false-negative rates, and all
of them do worse on:

- non-native writers and translated text
- short texts (under ~150 words; under 40 the tool refuses a verdict)
- AI text that was edited by a person, or human text polished by AI
- languages the signals were not tuned on

Limitations specific to the perplexity signals (`--model`, Python only):

- **GPT-2 only knows English.** Run on Romanian (or any other language)
  text, it finds everything unpredictable, gives a high perplexity, and
  the signal reads as "human" even for AI text. For Romanian use
  `--model readerbench/RoGPT2-base` instead (see
  [Perplexity](#perplexity-optional) for how to install it).
- **The perplexity scale is tuned for GPT-2 on English.** Other models,
  RoGPT2 included, have their own typical perplexity range, so expect to
  retune the thresholds in `score_text()` against a few known texts.
- A model's perplexity is lowest on text that resembles its own training
  data and output style, so a small model like GPT-2 is weaker against
  text from much newer, larger models.

The output is a set of inspectable signals plus a rough score, so that a
person can make an informed call. The thresholds are sensible defaults,
not values calibrated on a labeled dataset. Do not use the result on its
own for decisions that affect someone (grades, hiring, accusations).

## What it measures

Each signal gives a 0–1 suspicion value times a weight. The composite is
the share of points earned out of the signals that **applied** to this
text: a signal without enough data (too few sentences or words) is shown
as `skipped` and does not count either way.

### Core signals (always in the score)

| Signal | Weight | Idea |
|---|---|---|
| Uniform sentence lengths | 25 | People mix short and long sentences; default LLM output is more even. Uses the coefficient of variation of sentence length (burstiness is shown too). |
| Stock phrases / connectors | 25 | Phrases assistants overuse: "moreover", "it is worth noting", "delve into", "plays a crucial role", "în plus", "de asemenea", "este important de menționat", "not only … but also", etc. The report lists the ones it found. |
| Low lexical diversity | 10 | MATTR (moving-average type-token ratio, 50-word window), which does not drift with text length the way raw or root TTR do. |
| Repeated 3-grams | 10 | Share of word trigrams that occur more than once. |
| Low punctuation variety | 10 | Number of distinct marks (`, ; : – — ( ) " … ! ?` and spaced hyphens). Apostrophes and in-word hyphens are ignored. |
| Low perplexity *(Python, `--model`)* | 25 | How predictable the text is to a language model. Computed with a sliding window, so long texts are not cut off. |
| Even perplexity across sentences *(Python, `--model`)* | 15 | Spread of per-sentence model loss. Humans swing between predictable and surprising sentences; LLM text stays flat. |

### Extended signals (shown always, scored only with `--extended`)

Weaker, formatting-level hints. A tidy human document is not evidence of
AI, so these are blended in only on request, and then at most
`--extended-weight` (default 30%) of the final score.

- uniform sentences-per-paragraph and words-per-paragraph (3+ paragraphs)
- unusually "clean" text: no double spaces, stray spaces or doubled punctuation (150+ words)
- uniform list-item lengths (3+ items)
- Markdown headers or `**bold**` left in plain text
- heavy em-dash (—) use
- invisible or non-standard space characters (zero-width, non-breaking, etc.)

### Informational only

Word-length statistics, stopword ratio and the guessed language are in
the `--json` output but do not affect the score. `--lang` only changes
which stopword list is used for that ratio.

### Verdict

| Composite | Verdict |
|---|---|
| ≥ 65 | Likely AI-generated (or heavily AI-edited) |
| 40–65 | Uncertain / mixed signals |
| < 40 | Likely human-written |
| fewer than 40 words | Too short to judge |

## Usage

Run the commands from the repository root. Input must be UTF-8. Example
inputs in seven languages are in [`samples/`](samples/README.md),
together with their current scores.

### Node.js

```sh
node with-node/ai_text_detector.js --file mytext.txt
node with-node/ai_text_detector.js --text "some text here"
node with-node/ai_text_detector.js --file mytext.txt --extended
node with-node/ai_text_detector.js --file mytext.txt --json
cat mytext.txt | node with-node/ai_text_detector.js
```

### Python

```sh
python with-python/ai_text_detector.py --file mytext.txt
python with-python/ai_text_detector.py --text "some text here"
python with-python/ai_text_detector.py --file mytext.txt --extended --json
cat mytext.txt | python with-python/ai_text_detector.py
```

On Windows, use `python` (or `py`) rather than `python3`, and prefer
`--file` over piping: Windows PowerShell 5.1 re-encodes piped text and
can turn Romanian diacritics into `?`.

#### Perplexity (optional)

The perplexity signals need PyTorch, Hugging Face `transformers` and a
language model. Everything else in the tool works without them.

**1. Create a virtual environment** (optional, keeps the packages out of
your global Python; `with-python/venv/` is already git-ignored):

```powershell
python -m venv with-python/venv
with-python\venv\Scripts\Activate.ps1
```

On macOS/Linux: `python3 -m venv with-python/venv` then
`source with-python/venv/bin/activate`.

**2. Install PyTorch.** The CPU-only build is enough for this tool and is
much smaller than the default GPU (CUDA) build, which needs several GB:

```powershell
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
```

On macOS the plain `pip install torch` is already CPU/Apple-Silicon only.
If you have an NVIDIA GPU and want to use it, pick the matching command
from [pytorch.org/get-started](https://pytorch.org/get-started/locally/).
`--no-cache-dir` stops pip from keeping a second copy of the download.

**3. Install transformers:**

```powershell
pip install --no-cache-dir transformers
```

**4. Run with a model.** For English, use GPT-2:

```powershell
python with-python/ai_text_detector.py --file mytext.txt --model gpt2
```

The model is downloaded from Hugging Face on first use (a few hundred MB)
and cached, so later runs work offline. Set `HF_HUB_OFFLINE=1` to forbid
downloads. If the model cannot be loaded, the perplexity signals are
skipped and the reason is printed.

**5. For Romanian, use RoGPT2** ([readerbench/RoGPT2-base](https://huggingface.co/readerbench/RoGPT2-base),
a GPT-2 model trained on Romanian, similar in size to GPT-2). No extra
package is needed; pass its name and it downloads on first use:

```powershell
python with-python/ai_text_detector.py --file samples/ro/ai.txt --model readerbench/RoGPT2-base
```

To download it ahead of time, for example before going offline:

```powershell
python -c "from transformers import AutoTokenizer, AutoModelForCausalLM as M; n='readerbench/RoGPT2-base'; AutoTokenizer.from_pretrained(n); M.from_pretrained(n)"
```

Larger variants exist (`readerbench/RoGPT2-medium`, `readerbench/RoGPT2-large`)
but need much more disk space and memory.

**Short on disk space?** Models are cached in `~/.cache/huggingface`
(`C:\Users\<you>\.cache\huggingface` on Windows). Point the cache at
another drive before the first run, and delete models you no longer need
from that folder:

```powershell
$env:HF_HOME = "D:\hf-cache"        # this session only
setx HF_HOME "D:\hf-cache"          # permanently, for new terminals
```

### Options

| Option | Node | Python | Meaning |
|---|---|---|---|
| `--file PATH` | ✓ | ✓ | Text file to analyze |
| `--text TEXT` | ✓ | ✓ | Text given on the command line |
| `--lang ro\|en` | ✓ | ✓ | Language hint for the stopword ratio |
| `--extended` | ✓ | ✓ | Blend the extended signals into the score |
| `--extended-weight W` | ✓ | ✓ | Share (0–1) for the extended signals, default 0.3 |
| `--json` | ✓ | ✓ | Full result as JSON |
| `--model NAME` | | ✓ | Hugging Face causal LM for perplexity |

### As a library

```js
const { scoreText } = require('./with-node/ai_text_detector');
const result = scoreText(text, 'en', { includeExtended: true });
```

```python
# run from with-python/ or add it to sys.path
from ai_text_detector import score_text
result = score_text(text, lang="en", model_name=None, include_extended=True)
```

## Tuning

All thresholds live in `scoreText()` / `score_text()` next to each signal.
The best improvement you can make is to collect a few dozen texts of the
kind you actually check, labeled human or AI, run them with `--json`, and
move the thresholds to where the two groups separate. Keep the phrase
lists in both editions in sync when you extend them.

