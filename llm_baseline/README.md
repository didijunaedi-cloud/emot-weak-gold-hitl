# Zero-shot LLM baseline

* Script: `gemini\_zero\_shot.py` (extracted from the notebook; needs env var `GEMINI\_API\_KEY`).
* Model actually used: `models/gemini-flash-latest` (alias; fallback after `models/gemini-3.8-flash` returned 503). The underlying version was not recorded. Run on approximately 28 September 2026 (date supplied by the author).
* Temperature: API default (1.0); not set explicitly. Instruction given in the user prompt (not as a system instruction). Output: one-line JSON with one emotion and one aspect label. One call per gold comment; up to 3 attempts.
* Failed or unparseable responses default to NETRAL / INFRASTRUKTUR. In the logged run, one request (gold index 9, zero-based) failed after three attempts with a 503 error and received these default labels. The script did not count responses that were returned but could not be parsed or that contained labels outside the label set, so that number is not available.
* Result on the 100 gold samples: macro-F1 0.218 (emotion), 0.281 (aspect).

