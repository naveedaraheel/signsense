# Status against the PRD (20 Dec 2026)

Every requirement in `PRD.md`, with what is actually built. **Done** means it works and is covered by tests or a measurement; it does not mean it is perfect. M = must, S = should, C = could.

## Functional requirements

| ID | Requirement (short) | Status | Where / note |
|---|---|---|---|
| FR-1 to FR-2 | Camera access, hand/body/face tracking on device | Done | `core/camera.ts`, `core/landmarks.ts` |
| FR-3 (M) | Tracking indicator, lighting warning | Done | `core/tracking.ts`, status line next to Start |
| FR-4 (M) | Segment the stream into signs | Done | `core/segmenter.ts`. Needs movement: 4 of 150 test clips were missed |
| FR-5 (M) | Classify into the vocabulary, top-5 with probabilities | Done, smaller vocabulary | **262 signs** trained (of 297 in the list; the dataset has too few videos for the rest, not the 300 in the PRD) |
| FR-6 (S) | Question marker from the face | **Not built** | The eyebrow classifier was not attempted. Questions are handled only by the phrase library |
| FR-7 (M) | Choose a setting (scenario) | Done | General, clinic, bank |
| FR-8 (M) | Re-rank with scenario prior and bigram model | Done | `core/context.ts`. Word top-1 23.5% to 50.4% (measured on the original 83 phrases) |
| FR-9 (M) | Glosses to English by rules and templates | Done | `core/translate.ts`: library, rules, words. The seq2seq model (C) was not built |
| FR-10 (M) | Dialogue history, clear and reset | Done | "Finish sentence", last 10 turns, in memory only, can be switched off |
| FR-11 (M) | Per-word confidence, words under a threshold highlighted, not colour alone | Done | Percentage plus the word "unsure" plus dashed border; threshold is a setting |
| FR-12 (M) | Tap a low-confidence word to pick an alternative, edit, or re-sign | Done | Tap a word: change to another guess, or remove it |
| FR-13 (M) | Speech only after confirmation | Done | Words are added only when tapped; Speak is a button |
| FR-14 (M) | Typed text to sign | Done | "English to sign" box |
| FR-15 (S) | Speech input | **Not built** | |
| FR-16 (M) | English to gloss; unknown words shown as text | Done | `core/toSigns.ts`. Rule-based and not checked by a fluent signer; fingerspelling is not available |
| FR-17 (M) | Avatar with play, pause, replay, speed | Done, simplified | A **2D skeleton figure** (hands, arms, head) driven by real landmark clips, not a 3D avatar. 262 signs have a clip; 35 do not |
| FR-18 (S) | Zoom on the hands | **Not built** | |
| FR-19 (S) | Store frequent phrases and corrections, adjust a per-user prior | Partial | "Teach it my signs" (record your own examples, optional storage, reset). Corrections do not update a prior |
| FR-20 (M) | Everything visual; sound has a text equivalent; visual alerts | Done | The only sound is Speak, and the sentence is always shown as text. Vibration is not used |
| FR-21 (M) | Text size, high contrast, dark mode, touch targets, keyboard, ARIA | Done | Settings menu, 6.0:1 to 21:1 contrast measured by calculation, 44 to 48 px targets, skip link. A manual keyboard and screen-reader test is still to do |
| FR-22 (M) | Privacy notice and consent on first run; nothing stored unless the user opts in | Done | Notice with an opt-in box; saving settings and taught signs is opt-in |

## Non-functional requirements

| ID | Target | Status | Result |
|---|---|---|---|
| NFR-1 | Latency under 1 s (laptop), 2 s (phone) | **Not yet recorded** | The page shows "Ready X ms after the sign ended" for every sign. No measurements are written down yet, and no phone was tested |
| NFR-2 | At least 15 FPS | **Not met** | 9 to 12 FPS on the team laptop with the tracker schedule in `core/schedule.ts` |
| NFR-3 | No video or landmarks leave the device | Done | No server. Tracking model files download from Google and jsDelivr unless the site is set up offline (`web/scripts/copy-vendor.mjs`) |
| NFR-4 | WCAG 2.1 AA: contrast, labels, keyboard | Partial | Contrast checked by calculation, labels and keyboard behaviour built in. **No manual audit** (keyboard-only run, screen reader) has been done |
| NFR-5 | $0 | Done | Everything free |
| NFR-6 | One command trains; fixed seeds | Done | `python -m src.train`, seed 42 |
| NFR-7 | Model under 10 MB | Done | 2.6 MB |

## Accuracy against the target

| Measure | Target | Result |
|---|---|---|
| Top-1 on held-out test clips | about 50% | **43.4%** (Python, 25 fps); **35.3% (±8)** in the live browser pipeline |
| Top-5 | about 80% | **68.5%** (Python); 64.7% (±8) in the browser |

Both targets were missed. The main cause is data: about 5 training clips per sign across 262 signs. The results are also optimistic for new people, because nearly all test clips come from signers who also appear in training (`docs/evaluation.md`).

## Not done, on purpose or for lack of time
- **Usability study / SUS** (milestone M6): a plan and a scoring tool exist (`docs/usability_study.md`, `ml/src/sus.py`), but **no study was run**, so there are no usability results.
- **Live public site:** the deploy workflow exists, but the model file and avatar clips are not in Git (licence and size), so the public page would have no model. The project is demonstrated **locally**.
- **Bias analysis by signer group or skin tone:** not possible; the dataset has no such labels.
- **Signer-independent evaluation:** not possible with this dataset's splits.
- **Review of the phrases and the avatar sign order by a fluent signer:** not done.
- **Phone testing.**

## Added beyond the PRD
- Optional **Focus** mode, a measured test of it (`ml/src/focus_eval.py`), and retraining from your own recordings (`ml/src/user_clips.py`, "Download my recordings").
- In-browser accuracy test on a folder of test videos (`core/videotest.ts`).
- Settings for unsure threshold, speech speed and history.
