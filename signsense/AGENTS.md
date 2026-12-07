# AGENTS.md: Rules for AI agents working on SignSense

Source of truth: `PRD.md`. Build milestones in the order of PRD Section 12.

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
