# Data statement

**Source.** Public comments on electric motorcycles from TikTok (3,032) and YouTube (1,781) collected January 2025 – August 2026 (3,803 after cleaning and deduplication).

**What is released (data/).** Text-free files only:

* `gold\_labels.csv`: 100 gold samples with the final gold label for emotion and aspect, the agreement flags (`emo\_agree`, `asp\_agree`: True if the two experts chose the same label before adjudication; released deliberately, they contain no individual annotator labels and allow the agreed-subset analyses to be reproduced) and the adjudication status (`text\_id`, `n\_words`, no text). **Individual annotator labels (A1, A2) are not released** (annotators did not consent to publication of their individual labels), so the inter-annotator statistics (kappa, A1–A2 F1, Figure 2 inter-expert reference) are reported in the paper but cannot be recomputed from the public files.
* `predictions\_seed{42,13,27,55}.csv`: for all 3,803 comments, the lexicon (weak) labels, split (train/val/test), per-model predictions and confidences, ensemble outputs and routing flags (`deadlock`, `lowconf`, `route`). Join key: `text\_id` = first 12 hex characters of sha1(cleaned text).

**What is withheld.** Comment text, timestamps and row numbers (platform terms of service and privacy: comments are third-party content and can identify their authors). Researchers can request the text from the corresponding author for non-commercial research only, with a commitment not to identify or contact the comment authors and not to redistribute the text \[DATA: didi.junaedi@student.uns.ac.id]. Only the TF-IDF baseline needs the text; every other number reproduces from the released files.

**Annotation.** Two domain experts annotated independently (blind to weak labels and predictions) after a 2-hour calibration and a 20-sample pilot; Cohen's kappa 0.238 (emotion) and 0.218 (aspect); disagreements were resolved by consensus of the same two annotators (22 agreed on both tasks, 78 adjudicated). Annotators were \[DATA: confirm wording on voluntariness/compensation and ethics exemption].

**Known limitations.** Single domain and period; gold is small (N = 100) and quota-sampled from the test split; gold labels are not independent of the annotators.

**Licence.** The released data are licensed under CC BY 4.0 (`LICENSE-DATA.md`); the code is licensed under the MIT License (`LICENSE`). Comment texts are third-party content and are not covered by either licence.

