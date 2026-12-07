# SignSense

Free, browser-based, two-way ASL ⇄ English translator with context awareness.
All inference runs on the device; no video leaves the browser. See `PRD.md`.

> Not a substitute for a human interpreter in medical or legal emergencies.

## Status
Milestone M0 (repo, CI, tooling, draft vocab). See `docs/WORKPLAN.md`.

## Setup
```bash
# web
cd web && npm install && npm run dev
npm test && npm run lint && npm run build

# ml
cd ml && python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pytest
```

## Licenses
Datasets (WLASL, How2Sign) have their own terms; see `data/README.md`. Academic use only.
