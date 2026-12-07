# Work plan (who does what)
Track A = ML and context. Track B = UI, accessibility, avatar. Both are built here step by step;
items marked HUMAN cannot be done by code and need you.

| Milestone | Build (AI-assisted) | HUMAN tasks |
|---|---|---|
| M0 | repo, CI, vocab draft, phrases, consent draft | push to GitHub; replace LICENSE name; get consent form reviewed; verify vocab with WLASL |
| M1a | camera, MediaPipe, tracking indicator | test on your own laptop/phone, report FPS |
| M1b | download/extract/split scripts | run downloads locally (needs internet + disk); record missing signs |
| M2a | UI, themes, consent, settings, mock data | keyboard + screen reader check |
| M2b | training code, ONNX export, parity test | run training on Colab/Kaggle GPU; send back real metrics |
| M2c | avatar + clip tool | record clips for the vocabulary |
| M3-M5 | segmenter, inference, re-ranker, integration | test live; tune thresholds with real signing |
| M6 | study materials, SUS form, analysis script | recruit volunteers (include Deaf/ASL-fluent people), run sessions |
| M7 | report outline, slides, deploy | final demo, submit |
