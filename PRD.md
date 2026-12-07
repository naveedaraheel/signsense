# SignSense: Product Requirements Document (PRD) and Build Guide

> **Audience:** an AI coding agent (and the two human developers) who must build this project end to end.
> **How to use this file:** read it fully before writing code. Section 12 gives the build order. Section 13 gives rules you must follow. If something here is unclear or conflicts with reality (for example, a dataset is unavailable), stop and ask instead of inventing.

---

## 1. Project Summary

**SignSense** is a free, browser-based, two-way translator between **American Sign Language (ASL)** and **English**, with **context awareness**.

- **Sign to English:** the user signs in front of a webcam or phone camera. The app extracts hand, face and body landmarks on the device, recognises signs, uses conversation context to correct ambiguous results, and outputs English text and speech.
- **English to sign:** a hearing person types or speaks. The app converts the text to a sequence of signs and plays them on an on-screen avatar.
- **Trust features:** per-word confidence, user confirmation before speaking, and on-device processing (no video leaves the device).

This is a university group project (ML course, Human-Computer Interaction aspects included). Team: **2 members**. Budget: **$0**. Timeline: **14 weeks**.

## 2. Problem Statement

There is no accessible, real-time, two-way tool that uses an ordinary camera to translate continuous ASL into correct English and back, while using conversation context and showing how confident it is. Existing tools are one-directional, need special hardware, recognise isolated signs only, or ignore context and facial grammar.

## 3. Goals and Non-Goals

### Goals
1. Recognise a **limited vocabulary of about 300 ASL signs** from a webcam in near real time.
2. Combine recognised signs into **English sentences** using scenario context (clinic, bank, general) and dialogue history.
3. Provide **English to sign** output through an avatar using a clip library for the same vocabulary.
4. Provide an **accessible, usable interface** with visible confidence and user correction.
5. Run **entirely on the client** at zero cost (static hosting, free tools).
6. Be **measurable**: report accuracy with and without context, latency and a usability score.

### Non-Goals (do not build these)
- Full ASL coverage, large vocabulary, regional variation, or fingerspelling-heavy content.
- Multiple signers at once or group conversation.
- Any paid API or cloud service. No user accounts. No server-side storage of video.
- Replacing human interpreters. The UI must say it is not a substitute in medical or legal emergencies.

## 4. Users

| User | Needs |
|---|---|
| Deaf or hard-of-hearing signer (primary) | Be understood in English; see and correct what the system thinks they said; privacy. |
| Hearing person (clinic, bank, school staff) | Read or hear the translation; reply in a way the Deaf user can see. |
| ASL learner (secondary) | Practice signs and see the avatar sign a word or phrase. |

## 5. Scope

- **Vocabulary:** about 300 signs, chosen from the overlap of (a) a healthcare and banking word list and (b) signs available in WLASL and in our own recordings. Store the final list in `data/vocab/vocab.json`.
- **Scenarios:** `general`, `clinic`, `bank`. Each scenario has a vocabulary prior and a phrase list.
- **Platform:** desktop and mobile browsers (latest Chrome and Edge; Safari best effort).
- **Languages:** English only for text and speech.

## 6. Functional Requirements

IDs are used in tests and commit messages. Priority: **M** = must, **S** = should, **C** = could (stretch).

### 6.1 Capture and landmarks
- **FR-1 (M):** Request camera permission, show a live preview, and allow start and stop.
- **FR-2 (M):** Extract per-frame landmarks in the browser using MediaPipe (hands, pose, face). No raw video is sent anywhere.
- **FR-3 (M):** Show a tracking indicator (hands detected or not, lighting warning).

### 6.2 Sign recognition
- **FR-4 (M):** Segment the landmark stream into sign candidates using hand visibility and motion energy (start when hands rise or move, end after a short rest).
- **FR-5 (M):** Classify each segment into the 300-sign vocabulary and return **top-k (k=5) with probabilities**.
- **FR-6 (S):** Detect a "question" marker from facial features (raised eyebrows and head tilt) with a simple threshold or small classifier.

### 6.3 Context and sentence building
- **FR-7 (M):** User selects a scenario before or during a conversation.
- **FR-8 (M):** Re-rank top-k candidates using: classifier probability, scenario prior, and a gloss bigram language model trained on the phrase lists. Output the best gloss sequence.
- **FR-9 (M):** Convert glosses to an English sentence using rules and templates. A small seq2seq model (for example t5-small) is optional (C).
- **FR-10 (M):** Keep dialogue history (last N turns) in memory for the session; allow clear and reset.

### 6.4 Confidence and confirmation
- **FR-11 (M):** Show per-word confidence (for example colour plus text label, not colour alone). Words below a threshold are highlighted.
- **FR-12 (M):** The user can tap a low-confidence word to pick from alternatives, edit the sentence, or re-sign.
- **FR-13 (M):** Text-to-speech runs only after the user confirms (button or gesture).

### 6.5 English to sign
- **FR-14 (M):** Accept typed text. **FR-15 (S):** Accept speech via the browser Web Speech API.
- **FR-16 (M):** Convert English to a gloss sequence (lookup and rules; unknown words fall back to showing the word as text, or fingerspelling if available).
- **FR-17 (M):** Play the sequence on the avatar with play, pause, replay and speed control. **FR-18 (S):** zoom on hands.

### 6.6 Personalisation (adaptive)
- **FR-19 (S):** Store locally (IndexedDB) the user's frequent phrases, corrections and signing speed; use corrections to adjust a per-user prior. Provide view, edit and reset.

### 6.7 Accessibility and settings
- **FR-20 (M):** Fully visual: every sound has a text equivalent; alerts use visual cues (and vibration on mobile where supported).
- **FR-21 (M):** Adjustable text size, high-contrast and dark mode, large touch targets, keyboard navigation, ARIA labels.
- **FR-22 (M):** Privacy notice and consent screen on first run. Nothing is stored unless the user opts in.

## 7. Non-Functional Requirements

| ID | Requirement | Initial target (adjust after measuring) |
|---|---|---|
| NFR-1 | Latency from end of sign to text shown | under 1 second on a mid-range laptop; under 2 seconds on a mid-range phone |
| NFR-2 | Frame processing | at least 15 FPS landmark extraction |
| NFR-3 | Privacy | no video or landmarks leave the device; no analytics trackers |
| NFR-4 | Accessibility | WCAG 2.1 AA for contrast, labels and keyboard use |
| NFR-5 | Cost | $0 to build, train and host |
| NFR-6 | Reproducibility | one command trains the model from the processed data; seeds fixed |
| NFR-7 | Size | model under 10 MB so it loads quickly in the browser |

## 8. System Architecture

All inference runs in the browser. Python is used only offline for data processing, training and export.

```
                ┌──────────────────────── Browser (client only) ─────────────────────────┐
 Camera ──▶ MediaPipe landmarks ──▶ Feature normaliser ──▶ Segmenter ──▶ ONNX sign model │
                                                                              │ top-k     │
 Scenario + history ──▶ Context re-ranker (prior + bigram LM) ◀──────────────┘           │
                                   │ gloss sequence                                       │
                                   ▼                                                      │
                     Gloss ▶ English builder ──▶ UI (confidence, edit, confirm) ──▶ TTS   │
                                                                                          │
 Typed / spoken text ──▶ English ▶ gloss ──▶ Clip library ──▶ Avatar renderer (three.js)  │
                └──────────────────────────────────────────────────────────────────────────┘

 Offline (Python):  datasets ──▶ landmark extraction ──▶ train PyTorch model ──▶ export ONNX ──▶ web/public/models/
```

### 8.1 Data flow (sign to English)
1. Each video frame gives landmarks: 2 hands x 21 points, a pose subset (shoulders, elbows, wrists, nose), and a face subset (eyebrows, eyes, mouth corners).
2. Normalise: translate to the shoulder midpoint, scale by shoulder width, mirror left-handed users if the user setting says so.
3. Build a feature vector per frame (x, y, z for each kept point; also velocity).
4. Segmenter groups frames into a sign segment; resample the segment to a fixed length (for example 32 frames).
5. Model outputs probabilities over the vocabulary.
6. Context re-ranker picks the best sequence; the English builder creates the sentence; the UI shows confidence.

### 8.2 Data flow (English to sign)
1. Normalise text (lowercase, strip punctuation).
2. Map words and phrases to glosses with `data/vocab/en_to_gloss.json` plus simple rules (drop articles, handle question words).
3. For each gloss, load a stored **landmark clip** (`web/public/clips/<gloss>.json`).
4. The avatar renderer plays the clips in sequence with short blends between them.

## 9. Technology Stack (all free)

| Layer | Choice | Notes |
|---|---|---|
| Frontend | React + TypeScript + Vite | Static build, deployed on GitHub Pages. |
| Landmarks | MediaPipe Tasks (Holistic or Hand, Pose and Face landmarkers) in the browser | Runs on device. |
| Inference | onnxruntime-web | Loads the exported `.onnx` model. |
| Avatar | three.js | MVP: a skeleton-style avatar (hands, arms, head) driven by landmark clips. Stretch: a rigged glTF character (use only freely licensed assets). |
| Speech | Web Speech API (`speechSynthesis`, `SpeechRecognition`) | Browser support varies; text input is the fallback. |
| Local storage | IndexedDB (via `idb`) | Personal data and settings only. |
| Training | Python 3.10+, PyTorch, NumPy, scikit-learn | Free GPU on Google Colab or Kaggle. |
| Export | `torch.onnx.export` | Quantise if size or speed needs it. |
| Tests | Vitest (web), pytest (ml), Playwright (a few end-to-end checks) | |
| CI | GitHub Actions (free tier) | Lint, test, build. |

## 10. Data and Models

### 10.1 Datasets
- **WLASL** (word-level ASL videos) for isolated signs. Use the subset that matches the chosen vocabulary. Some video links are dead, so download what is available and record the final counts in `data/README.md`. **Check the dataset license and terms before use; keep it for academic use only.**
- **How2Sign** (continuous ASL with English text) for optional pre-training and for building the gloss bigram prior. Large; use only a small part if storage or time is limited.
- **Own recordings:** the two members and consenting volunteers record extra samples for domain signs (clinic and bank). Use a consent form (`docs/consent_form.md`). Store only landmarks, not video, in the repo.

### 10.2 Sign model
- Input: sequence of 32 frames x F features (F about 150 to 260 depending on kept landmarks).
- Architecture (start simple): 1D-CNN or small GRU, then a small Transformer encoder if time allows. Keep under 10 MB.
- Augmentation: random scale, rotation, small translation, speed change, left-right mirroring, landmark dropout.
- Loss: cross-entropy with label smoothing. Report top-1 and top-5 accuracy and a confusion matrix.

### 10.3 Context re-ranker
- Score for a candidate gloss `g` at position `t`:
  `score = a*log P_model(g) + b*log P_scenario(g) + c*log P_bigram(g | previous gloss) + d*log P_user(g)`
- Weights `a, b, c, d` are tuned on a validation phrase set. Beam search of width 3 to 5 over the top-k candidates.
- `P_scenario` comes from the scenario phrase lists. `P_bigram` is estimated from the phrase lists (and optionally How2Sign). `P_user` is the optional personal prior (FR-19).

### 10.4 Gloss to English
- Version 1: rule and template based (for example `PAIN HEAD YOU?` becomes "Do you have a headache?" using a phrase table in `data/phrases/`).
- Version 2 (optional): fine-tune t5-small on gloss/English pairs and run it in ONNX.
- Always allow the user to edit the output.

## 11. Repository Structure

```
signsense/
├── README.md                    # setup, run, demo link
├── PRD.md                       # this file
├── AGENTS.md                    # short rules for AI agents (copy of Section 13)
├── LICENSE
├── .github/workflows/ci.yml     # lint, test, build
├── data/
│   ├── README.md                # sources, licenses, counts, how to download
│   ├── vocab/
│   │   ├── vocab.json           # the ~300 signs: id, gloss, category, scenarios
│   │   └── en_to_gloss.json     # English words/phrases to glosses
│   ├── phrases/
│   │   ├── clinic.json          # sample phrases (gloss sequence + English)
│   │   ├── bank.json
│   │   └── general.json
│   ├── raw/                     # downloaded videos (gitignored)
│   └── processed/               # landmark .npy files (gitignored, small samples allowed)
├── ml/
│   ├── requirements.txt
│   ├── configs/default.yaml     # vocab path, frame count, hyperparameters
│   ├── src/
│   │   ├── extract_landmarks.py # video to landmarks (MediaPipe, Python)
│   │   ├── dataset.py           # loading, splits, augmentation
│   │   ├── features.py          # normalisation + feature builder (must match web/)
│   │   ├── model.py             # CNN/GRU/Transformer classifier
│   │   ├── train.py
│   │   ├── evaluate.py          # top-1/top-5, confusion matrix, context ablation
│   │   ├── build_bigram.py      # gloss bigram and scenario priors
│   │   └── export_onnx.py       # writes to web/public/models/
│   ├── notebooks/               # Colab/Kaggle notebooks for training
│   └── tests/                   # pytest (feature parity, shapes, export check)
├── web/
│   ├── package.json
│   ├── vite.config.ts
│   ├── index.html
│   ├── public/
│   │   ├── models/              # sign_model.onnx, bigram.json, priors.json
│   │   └── clips/               # <gloss>.json landmark clips for the avatar
│   └── src/
│       ├── main.tsx
│       ├── App.tsx
│       ├── types.ts             # shared types (see Section 14)
│       ├── core/
│       │   ├── camera.ts        # getUserMedia, frame loop
│       │   ├── landmarks.ts     # MediaPipe wrapper
│       │   ├── features.ts      # normalisation (parity with ml/src/features.py)
│       │   ├── segmenter.ts     # sign segmentation
│       │   ├── classifier.ts    # onnxruntime-web inference, top-k
│       │   ├── reranker.ts      # context re-ranking, beam search
│       │   ├── glossToEnglish.ts
│       │   ├── englishToGloss.ts
│       │   ├── faceMarkers.ts   # question / urgency cues
│       │   └── speech.ts        # TTS and STT wrappers
│       ├── avatar/
│       │   ├── AvatarCanvas.tsx # three.js scene
│       │   ├── player.ts        # clip sequencing, blending, speed
│       │   └── rig.ts           # landmark clip to skeleton mapping
│       ├── components/          # CameraView, ConfidenceText, ScenarioPicker,
│       │                        # ChatPanel, SettingsPanel, ConsentDialog, ...
│       ├── state/               # store (Zustand or React context)
│       ├── storage/             # IndexedDB helpers
│       ├── styles/              # tokens, themes (light, dark, high contrast)
│       └── tests/               # Vitest unit tests
├── e2e/                         # Playwright smoke tests
├── scripts/
│   ├── make_vocab.py            # builds vocab.json from WLASL + word lists
│   └── record_clips.py          # record landmark clips for the avatar library
└── docs/
    ├── proposal.docx
    ├── presentation.pptx
    ├── consent_form.md
    ├── usability_study.md       # tasks, SUS questionnaire, results
    └── evaluation.md            # metrics, tables, ablation results
```

## 12. Build Order, Tasks and Acceptance Criteria

Members: **A** = ML and context. **B** = UI, accessibility and avatar. Work marked parallel can run at the same time.

| # | Milestone | Owner | Weeks | Depends on | Acceptance criteria |
|---|---|---|---|---|---|
| M0 | Repo, CI, tooling, vocab list, consent form | A+B | 1–2 | none | Repo builds; `vocab.json` has about 300 entries; CI passes. |
| M1a | Web app skeleton: camera, MediaPipe landmarks, tracking indicator | B | 3–4 | M0 | FR-1 to FR-3 work; at least 15 FPS on a laptop. |
| M1b | Data pipeline: download, extract landmarks, splits | A | 3–5 | M0 | Processed arrays exist; class counts reported in `data/README.md`. |
| M2a | Interface: scenario picker, chat panel, confidence text, settings, consent, themes | B | 5–8 | M1a | FR-7, FR-11, FR-12, FR-20 to FR-22 done with mock data; keyboard and screen-reader check passes. |
| M2b | Sign model training and evaluation | A | 5–9 | M1b | Reports top-1 and top-5 on the test split; ONNX export under 10 MB; feature parity test passes. |
| M2c | Avatar MVP and clip library | B | 6–10 | M1a | FR-14, FR-16, FR-17 work for all vocabulary glosses. |
| M3 | Segmenter and in-browser inference | A | 9–10 | M2b | A signed sign appears as top-k in the UI in under 1 second. |
| M4 | Context re-ranker, gloss to English, history | A | 9–11 | M2b | Ablation shows sentence accuracy with context versus without, on a scripted phrase set. |
| M5 | Integration, confirmation flow, TTS | A+B | 11–12 | M2a, M3, M4 | End-to-end demo: sign, see sentence, correct, confirm, speak; then reply to sign. |
| M6 | Usability test with volunteers, fixes, personalisation (if time) | A+B | 12–13 | M5 | SUS score and task completion recorded in `docs/usability_study.md`. |
| M7 | Report, presentation, final demo, deploy to GitHub Pages | A+B | 13–14 | M5 | Live demo link works; docs updated. |

**Fallbacks:** if sentence-level accuracy is too low by week 9, ship an isolated-sign mode with a phrase list (the user picks the next phrase from suggestions). If free GPU time is limited, use a smaller model or fewer classes.

## 13. Rules for the AI Agent (also copy into `AGENTS.md`)

1. **Read this PRD first.** Implement milestones in order; do not skip ahead.
2. **Zero cost.** Never add a paid API, paid hosting or a service that needs a credit card.
3. **Privacy first.** Do not upload video or landmarks anywhere. No analytics. Store personal data only locally and only with consent.
4. **Do not invent data, results, citations or metrics.** If a dataset or file is missing, say so and propose options. Report real numbers from real runs.
5. **Keep feature code identical** in `ml/src/features.py` and `web/src/core/features.ts`. Add a parity test that compares outputs on the same sample.
6. **Typed and tested.** TypeScript strict mode; Python type hints. Add tests for every module in `core/` and `ml/src/`.
7. **Small commits** referencing requirement IDs (for example `FR-8: add beam search re-ranker`).
8. **Accessibility is a requirement, not polish.** Never rely on colour alone; every control has a label and keyboard access.
9. **Check licenses** for every dataset, model and asset; record them in `data/README.md` and `README.md`.
10. **Ask before large decisions** (changing vocabulary size, swapping the avatar approach, adding a server).
11. **Definition of done** for a task: code, tests passing, docs updated, acceptance criteria met, no console errors.

## 14. Key Interfaces (TypeScript; mirror in Python where needed)

```ts
type Scenario = "general" | "clinic" | "bank";

interface Landmarks {            // one frame
  t: number;                     // timestamp ms
  leftHand?: number[][];         // 21 x [x,y,z]
  rightHand?: number[][];
  pose?: number[][];             // kept subset
  face?: number[][];             // kept subset
}

interface SignCandidate { gloss: string; prob: number; }
interface SegmentResult { start: number; end: number; topK: SignCandidate[]; }

interface WordResult {           // after re-ranking
  gloss: string;
  english: string;
  confidence: number;            // 0..1
  alternatives: SignCandidate[];
}

interface Utterance {
  words: WordResult[];
  isQuestion: boolean;
  sentence: string;              // editable
  confirmed: boolean;
}

interface AvatarClip { gloss: string; fps: number; frames: Landmarks[]; }

interface UserSettings {
  textScale: number; theme: "light" | "dark" | "contrast";
  dominantHand: "left" | "right"; confidenceThreshold: number;
  saveHistory: boolean; speechRate: number;
}
```

Core function signatures (implement exactly so modules can be tested in isolation):

```ts
segment(frames: Landmarks[]): Landmarks[][]
classify(segment: Landmarks[]): Promise<SegmentResult>
rerank(results: SegmentResult[], scenario: Scenario, history: Utterance[]): WordResult[]
glossToEnglish(words: WordResult[], isQuestion: boolean): string
englishToGloss(text: string): string[]
playClips(glosses: string[], speed: number): Promise<void>
```

## 15. UI Screens

1. **Consent and welcome:** what is processed, that video stays on device, not a substitute for interpreters.
2. **Main conversation screen:** left, camera view with tracking indicator; right, chat panel with the current sentence (words coloured and labelled by confidence), alternatives on tap, Confirm and Speak button; below, text box and microphone for the hearing person; avatar panel with play, replay, speed and zoom.
3. **Scenario picker:** cards for General, Clinic, Bank (changes vocabulary priors).
4. **Settings:** text size, theme, dominant hand, confidence threshold, speech rate, history on/off, reset personal data.
5. **Help and practice:** list of supported signs with avatar preview (also serves ASL learners).

HCI principles to apply and mention in the report: visibility of system status, user control and error recovery, consistency, recognition over recall, accessibility (WCAG 2.1), inclusive design (left- and right-handed signers, different lighting and skin tones in test data).

## 16. Evaluation Plan

| Measure | Method | Initial target |
|---|---|---|
| Sign accuracy | Top-1 and top-5 on held-out signers, if the data allows signer-independent splits | Top-1 about 50% or more, top-5 about 80% or more (adjust to what the data supports) |
| Context benefit | Same scripted phrase set with and without re-ranker (ablation) | Sentence accuracy improves over the baseline |
| Latency | Timer from segment end to text shown, on laptop and phone | Within NFR-1 |
| Usability | SUS questionnaire and task completion with volunteers | SUS of 68 or higher is average; report the real score |
| Accessibility | Keyboard-only run, screen-reader check, contrast audit | No blocking issues |

Report honest results, including failures, in `docs/evaluation.md`.

## 17. Privacy, Ethics and Risks

- **Privacy:** on-device processing; consent and clear data statements; local-only storage; reset button.
- **Bias:** include varied signers, lighting and skin tones in recordings; report accuracy by group where possible.
- **Over-trust:** show confidence; require confirmation; show a disclaimer for emergencies.
- **Community:** involve Deaf and ASL-fluent volunteers in review and testing, not only as test subjects.

| Risk | Likelihood | Mitigation |
|---|---|---|
| Limited continuous ASL data | High | Small domain; isolated-sign model plus phrase list as fallback. |
| Free GPU limits | Medium | Small model; checkpoint often; train on a subset first. |
| WLASL links unavailable or license limits | Medium | Use available subset; record own samples; document counts. |
| Browser speech APIs inconsistent | Medium | Text input always available. |
| Avatar quality is low | Medium | Ship the skeleton-style avatar as MVP; rigged avatar only as stretch. |
| Team size (2 people) | High | Strict scope; parallel tracks; weekly check-in. |

## 18. Glossary

- **ASL:** American Sign Language, a full language with its own grammar.
- **Gloss:** a written label for a sign, usually in capital letters (for example `PAIN`).
- **Landmarks:** x, y, z coordinates of body, hand and face points from MediaPipe.
- **Top-k:** the k most likely signs the model returns with probabilities.
- **Re-ranking:** reordering candidates using context.
- **SUS:** System Usability Scale, a standard 10-question usability survey.
- **ONNX:** a portable model format that can run in the browser.
