# SignSense

Free, browser-based, two-way ASL ⇄ English translator with context awareness.
All inference runs on the device; no video leaves the browser. See `PRD.md`.

> Not a substitute for a human interpreter in medical or legal emergencies.

## Status
Working locally: sign to English (262 signs, with context, confidence marks and confirmation) and English to sign (typed text,
2D skeleton avatar). About 43% top-1 / 68% top-5 on held-out test clips (see `docs/evaluation.md`).
Requirement-by-requirement status, with what is missing: `docs/prd_status.md`. Terms of the datasets mean the trained model and
avatar clips are **not** committed; see "Run the demo" below.

## Setup
```bash
# web
cd web && npm install && npm run dev
npm test && npm run lint && npm run build

# ml
cd ml && python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pytest
```

## Run the demo (locally)
1. `cd ml` then `python -m src.export_context` (writes `context.json` and `to_signs.json` into `web/public/models/`).
2. Train and export the model (needs the processed landmarks): `python -m src.train --name cnn_live`, then `python -m src.export_onnx --name cnn_live`.
3. Build the avatar clips: `python -m src.make_avatar_clips`.
4. `cd web` then `npm run dev`, open the address shown, allow the camera.

## Licenses
Datasets (WLASL, How2Sign) have their own terms; see `data/README.md`. Academic use only.
