A language-agnostic (tested with Romanian + English) heuristic tool that
estimates how "AI-generated-like" a piece of text is, using stylometric
and statistical signals rather than a black-box classifier.

IMPORTANT / HONEST LIMITATIONS
-------------------------------
There is no reliable, general-purpose way to *prove* a text was written by
an AI. All public detectors (including commercial ones) have real false
positive/negative rates, and they are demonstrably worse on:
  - non-native writers / translated text
  - short texts (< ~150 words)
  - heavily edited AI text or heavily "AI-polished" human text
  - languages the underlying signal wasn't tuned on

This script does NOT give you a verdict of fact. It gives you a set of
transparent, inspectable signals plus a rough composite score, so a human
can make an informed judgment call. Do not use this to make high-stakes
decisions (e.g. academic penalties) without corroborating evidence.

WHAT IT MEASURES
-----------------
1. Sentence-length uniformity ("burstiness") - human writing tends to mix
   short and long sentences; a lot of default LLM output is more uniform.
2. Lexical diversity (type-token ratio, corrected for length).
3. Word-length uniformity.
4. Repeated n-gram ratio - excessive repetition of 3/4-grams.
5. Stopword ratio (very rough function-word density check, RO + EN lists
   included; extend `STOPWORDS` for other languages).
6. Discourse-connector density - LLMs overuse certain transition/hedging
   phrases ("moreover", "furthermore", "it is worth noting", "în plus",
   "de asemenea", "este important de menționat", etc).
7. Punctuation variety - human text usually has more punctuation variety
   (dashes, ellipses, exclamations) relative to sentence count.

   python only
8. (Optional) Perplexity from a local causal language model, if you have
   `transformers` + a local/cached model available. This is the strongest
   signal when available, but is optional because it requires a model.

 There is no built-in perplexity/local-LLM option in the Node version (no bundled ML runtime).

USAGE WITH PYTHON
-----
	```python
    python3 ai_text_detector.py --file mytext.txt
    python3 ai_text_detector.py --text "some text here"
    echo "some text" | python3 ai_text_detector.py

    # with an optional local HF model for perplexity (needs transformers+torch
    # and a model already downloaded/cached locally):
    python3 ai_text_detector.py --file mytext.txt --model gpt2
	```

USAGE WITH NODE.JS
-----
	```javascript
   node ai_text_detector.js --file mytext.txt --lang ro
   node ai_text_detector.js --text "some text here" --lang en
   type mytext.txt | node ai_text_detector.js          (Windows)
   cat mytext.txt | node ai_text_detector.js            (macOS/Linux)
   ```

 No dependencies required — pure Node.js standard library.