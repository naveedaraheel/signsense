# Evaluation
Only real, measured numbers go here (PRD Section 16).

## Baseline: PCA + logistic regression (12 Dec 2026)
- Data: 262 signs from WLASL (Hugging Face copy), 1,942 videos, stratified split
  (train 1,349 / val 291 / test 302), median 5 training videos per sign.
- Input: 32 frames x 224 features (shoulder-centred landmarks), flattened, standardised,
  PCA to 128 dimensions, multinomial logistic regression. Trained on the train split only.

| Split | Videos | Top-1 | Top-5 |
|---|---|---|---|
| Validation | 291 | 16.5% | 40.5% |
| Test | 302 | 17.9% | 38.4% |
| Random guess | | 0.4% | 1.9% |

Caveats: about 99% of test videos come from a signer who also appears in training, so this
measures known signers and is optimistic for new people. Signs with fewer than 4 videos have no
test video (3 signs). Landmark extraction ran on the CPU with MediaPipe (hands, pose lite, face).
Live browser tracking ran at 9 to 11 frames/s on an HP EliteBook 840 G6 (target was 15).

## 1D-CNN with augmentation (12 Dec 2026)
- Model: 1D-CNN, 657,350 parameters (2.6 MB as float32, limit 10 MB). Input 32 x 224 features.
- Training: AdamW, one-cycle learning rate, label smoothing 0.1, 80 epochs, seed 42, about 5 minutes on
  an HP EliteBook 840 G6 (CPU). Augmentation: scale, rotation, shift, time warp, dropped frames, noise,
  left-right mirroring (25% of samples). Best epoch chosen on validation; test evaluated once.

| Split | Videos | Top-1 | Top-5 |
|---|---|---|---|
| Validation (best epoch, chosen on this) | 291 | 40.5% | 69.1% |
| Test | 302 | 37.1% | 65.6% |

- Compared with the baseline on test: top-1 17.9% -> 37.1%, top-5 38.4% -> 65.6%.
- With 302 test videos a single measurement is uncertain by about +/-5 percentage points (95% interval).
  Small differences between variants from one run are not reliable; use several seeds for ablations.
- Same caveat as above: about 99% of test videos come from signers who also appear in training.
- Target in the PRD (about 50% top-1, 80% top-5) is not met with about 5 training videos per sign.

## In-browser test with real clips (13 Dec 2026)
60 clips drawn at random from the held-out test split, played at normal speed through the live pipeline
(browser tracking at about 9 frames per second -> sign detection -> ONNX model). Chrome, HP EliteBook 840 G6.

| | Clips | Top-1 | Top-5 |
|---|---|---|---|
| All clips | 60 | 28% (+/-11) | 47% (+/-13) |
| Sign found, excluding 4 clips where none was detected | 56 | 30% | 50% |
| Short clips (under 20 frames processed) | 21 | 14% | 29% |
| Longer clips (20 or more frames processed) | 39 | 36% | 56% |
| Python, all test videos at 25 fps (for comparison) | 302 | 37.1% | 65.6% |

- One sign per clip was found in 55 of 60 clips, none in 4 (CHECK, FOOD, GO, ONE), two in 1.
- Longer clips match Python's top-1 (36% vs 37.1%), so the TypeScript features, the ONNX export and the model agree
  with training. The loss is concentrated in short, fast signs, which reach the model as only 6 to 8 frames at the
  live tracking speed.
- The first clip took 42 s (start-up cost); later clips took about 3 s.
- With 60 clips the margin is about +/-11 to 13 points, so only the large differences above are meaningful.
- Next: train with frame-rate variants (25, 12 and 8 fps) and evaluate at those rates on all 302 test videos.

## Training at live frame rates (13 Dec 2026)
Each training clip is also prepared with every 2nd and every 3rd frame kept (about 12 and 8 fps, the speed
the browser tracks at), one version picked at random per sample. The best epoch is chosen by the mean of the
validation scores at 25 and 8 fps. Evaluated at all three rates on the 302 test videos (one run each, seed 42).

| Model | Rate | Val top-1 | Val top-5 | Test top-1 | Test top-5 |
|---|---|---|---|---|---|
| Trained at 3 rates (cnn_live) | 25 fps | 40.2% | 72.5% | 43.4% | 68.5% |
| | ~12 fps | 41.2% | 71.5% | 41.7% | 67.9% |
| | ~8 fps | 39.2% | 71.1% | 40.4% | 67.2% |
| Full speed only (cnn_fullspeed) | 25 fps | 40.2% | 71.8% | 37.1% | 72.2% |
| | ~12 fps | 38.1% | 70.8% | 37.1% | 69.2% |
| | ~8 fps | 37.8% | 68.0% | 34.1% | 67.5% |

- cnn_live was chosen on the validation scores (equal or better in all six cells), not on test.
- Top-1 is 5 to 6 points higher at every rate, including full speed, so part of the gain is more varied training
  data rather than frame-rate robustness alone. Top-5 is unchanged within the noise.
- Single runs are noisy (about +/-5 points at 302 clips). The first baseline run of the old recipe scored 65.6% top-5
  and this one 72.2%: only the rule for picking the best epoch changed. Repeat with several seeds before claiming
  a small difference.
- Thinning clips to about 8 fps cost the full-speed model only about 3 points of top-1 here. That does not explain
  the larger browser gap on short clips (14% vs 36%), which has other causes still to be measured.

## First 150-clip browser run: tracker crash (13 Dec 2026)
- The run processed clips 1 to 73 normally. At clip 74 (LINE__33335.mp4) MediaPipe's hand tracker raised an internal
  error ("ROI width and height must be > 0") and stayed broken, so clips 74 to 150 returned no frames. The reported
  17% / 32% over 150 clips is therefore not a measure of accuracy; 77 of the 79 "no sign found" clips are this crash.
- Clips 1 to 73 (alphabetical A to L, 73 clips, margin about +/-11): top-1 36%, top-5 66%. Where a sign was found
  (71 clips): 37% and 68%. This matches Python (37.1% / 65.6% first model; 43.4% / 68.5% at full speed for the
  retrained model), so the browser pipeline agrees with training when the tracker does not crash.
- On the 23 clips processed in both browser runs (old model vs new model), top-1 35% -> 48% and top-5 48% -> 70%
  (new model won 5 clips, old won 2): same direction as Python but too few clips to be conclusive.
- The CSV did not record which model was loaded; it now does (classes.json carries the model name and export date).
- Fix: on a tracker error the page now rebuilds the tracker (video test: retries the clip once; live camera: restarts
  and shows a notice). Without this, one error would have disabled recognition until the page was reloaded.

## Full in-browser run, 150 test clips (14 Dec 2026)
Model: cnn_live (exported 2026-12-14). Chrome on an HP EliteBook 840 G6, clips played at normal speed through the
live pipeline (tracking at roughly 10 to 12 frames per second -> sign detection -> ONNX model). Clips drawn at random
from the held-out test split (seed 1). Run time 7.4 minutes (median 2.7 s per clip, first clip 14 s warm-up).

| | Clips | Top-1 | Top-5 |
|---|---|---|---|
| All clips (a missed sign counts as wrong) | 150 | 35.3% (+/-8) | 64.7% (+/-8) |
| Clips where a sign was detected | 144 | 37% | 67% |
| Python, same model, 8 to 12 fps, all test videos | 302 | 40.4 to 41.7% | 67.2 to 67.9% |

- The browser result is inside the margin of the Python measurements, so the live pipeline agrees with training.
- Segmentation: exactly one sign in 142 clips, two in 2, none in 6. Of the six: one tracker crash (LINE__33335.mp4,
  which crashes MediaPipe's hand tracker on every attempt, even on a freshly built tracker), one clip that produced a
  single frame (BABY__69217), and four clips (ANGRY, GO, OPEN, TALK) where hands were visible throughout but only
  4 to 6 frames counted as movement. The segmenter needs a hand to be moving, so slow or held signs can be missed.
  Known limitation, to revisit with real users rather than tuning on these clips.
- Short clips (under 20 frames processed, 33 clips): 27% / 52%. Longer clips (117): 38% / 68%. Margin about +/-15 for the
  short group, so this is only a hint.
- Paired comparison, same 60 clips as the first browser run: old model 28% / 47%, cnn_live 42% / 73%. cnn_live got 12
  clips right that the old model missed and lost 4 (exact sign test, two-sided p about 0.08: suggestive, not conclusive).
  Two fewer clips with no sign found also contributed (segmentation varies between runs on identical clips).
- Known threats to validity: about 99% of test clips come from signers also in training; the clips are WLASL videos,
  not webcam footage from new signers, which the usability study must cover; one run, one seed.

## Context awareness, measured offline (14 Dec 2026)
Model cnn_live at the live frame rate (every 3rd frame). Phrases from data/phrases/*.json (67 of 83 testable: every word
must be a model class with at least one held-out clip). For each phrase, one clip per word was drawn 30 times from the
TEST split; the sentence model for a phrase was built without that phrase (leave-one-out). The two strengths were chosen
on VALIDATION clips (w=1.0, penalty=1.0), then measured once on test. Previous words are taken as confirmed (true).

| Setting | Word top-1 | Word top-5 | Phrase top-1 | Phrase top-5 |
|---|---|---|---|---|
| No context | 23.5% | 61.2% | 6.0% | 26.1% |
| Scenario words only (penalty 1.0) | 24.3% | 63.4% | 6.0% | 29.1% |
| Sentence model only (w 1.0) | 49.0% | 77.1% | 10.4% | 44.9% |
| Both (w 1.0, penalty 1.0) | 50.4% | 77.8% | 11.2% | 46.4% |

- The sentence model is the main gain; the setting filter adds little because the classifier rarely confuses a clinic
  word with a bank word. A phrase counts as right only if every word is right, hence the low phrase figures.
- Words inside the phrases are harder than the average sign (23.5% with no context against about 40% overall): the
  frequent words (ME, YOU, NEED, ...) have few training clips. Collect more clips for the most frequent words first.
- Caveats: (1) the 83 phrases were written by the project team, share patterns, and have not been checked by a fluent
  signer; leave-one-out removes the phrase itself but not its near-duplicates, so signing sentences unlike these would
  gain less; (2) context uses the true previous word, which assumes the user confirms each word; (3) one run.
- The web port reproduces Python's re-ranked top five on 36 sample inputs (src/tests/context.test.ts).

## Personalisation: "Teach it my signs" (FR-19), method (15 Dec 2026)
RESULTS: NOT YET MEASURED. The numbers below are to be filled in from a real run in the page, not estimated.

Method. The user records 3 examples of each of several words. Each example is the 32 x 224 feature sequence the model
sees (landmark numbers only, no video). For a new sign, the RMS distance to the nearest stored example of each taught word
re-weights that word's probability: log p' = log p_model + gamma * (score - mean score over taught words), where score is
minus the distance divided by tau (the typical distance between two examples of the same word, measured on the user's own
examples). The model file is not retrained. Words that were not taught are unchanged, and nothing changes until two words
have at least 2 examples each.

Measurement. "Check how much it helps" runs a leave-one-out test on the user's own examples: each example is treated as a
new sign, scored against the others, and compared with the model alone, at gamma 0, 1, 2 and 4. The best gamma (smallest on a
tie) is then used. Caveats to state in the report: the examples were recorded in one sitting, gamma is chosen on the same
examples (so the table is an upper estimate), and the sample is tiny (a few words, 3 examples each). A fairer test would
record a second session on another day and score it against the first.

| Taught words | Examples per word | Model alone top-1 / top-5 | With taught signs top-1 / top-5 | Chosen gamma |
|---|---|---|---|---|
| (fill in from the page) | | | | |

## Phrase library grew after the context measurement (17 Dec 2026)
data/phrases now holds 128 phrases (was 83): 45 were added on 17 Dec so more demo sentences translate to proper English
(for example "ME EYE PAIN" -> "My eye hurts."). The context figures above were measured on the ORIGINAL 83 phrases and were
NOT re-measured; the shipped context.json is built from all 128, so the page's context behaviour differs slightly from
what those tables describe. To refresh the numbers run `python -m src.context_eval --name cnn_live` (needs the clip data).
Phrases that are not in the library get an English sentence from a few grammar rules (e.g. "ME KNEE PAIN" -> "My knee
hurts.") or, failing that, the words in order; the page labels which of the three was used.

## Still to measure (20 Dec 2026)
Nothing in these tables is measured yet. Fill them from real runs and keep the date, the machine and the number of signs.

**NFR-1, latency from the end of a sign to the guesses appearing** (the page prints "Ready X ms after the sign ended" under the guesses; target under 1000 ms on a laptop, under 2000 ms on a phone).

| Device (model, browser) | Signs timed | Median ms | Slowest ms | Under target? |
|---|---|---|---|---|
| laptop: TO MEASURE | 20 | | | |
| phone: TO MEASURE | 20 | | | |

**NFR-2, frames per second** (the status line shows live FPS; target 15). Earlier notes (`docs/m1a_test_notes.md`) record 9 to 12 FPS on the team laptop. Re-measure with the final build and say which trackers ran.

**NFR-4, accessibility check by a person.** Do the whole flow with only the keyboard (Tab, Shift+Tab, Enter, Space, Esc) and then once with a screen reader (Narrator on Windows: Win+Ctrl+Enter). Note anything that cannot be reached, has no label, or is announced wrongly.

**English to sign (FR-14, 16, 17).** 262 of 297 signs have a clip; 35 do not (LOOK, WELL, LITTLE, HUNDRED, HAND, FINGER, CHEST, LEG, KNEE, FOOT, FEVER, RASH, BLEED, FAINT, BROKEN, BURN, ITCH, SWELL, CLINIC, PHARMACY, PILL, SHOT, AMBULANCE, DIET, ACCOUNT, CREDIT, WITHDRAW, CASH, FEE, ID, PASSWORD, BILL, APPLY, INCOME, JOB). The sign order produced by `toSigns.ts` is rule-based and has not been reviewed by a fluent signer.
