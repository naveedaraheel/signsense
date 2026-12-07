#!/usr/bin/env bash
# Creates labels, milestones and one issue per PRD milestone. Needs GitHub CLI: gh auth login
# Usage (inside the cloned repo): bash scripts/create_github_issues.sh
set -euo pipefail
REPO=$(gh repo view --json nameWithOwner -q .nameWithOwner)
for l in "track:A-ml" "track:B-ui" "milestone"; do gh label create "$l" --force >/dev/null; done

mk() { # title | labels | body
  gh api "repos/$REPO/milestones" -f title="$1" >/dev/null 2>&1 || true
  gh issue create --title "$1" --label "$2" --milestone "$1" --body "$3" >/dev/null && echo "created: $1"
}
mk "M0 Repo, CI, tooling, vocab" "milestone" "Acceptance: repo builds; vocab.json ~300 entries; CI passes. See PRD s12."
mk "M1a Web skeleton: camera + MediaPipe" "milestone,track:B-ui" "FR-1..FR-3, >=15 FPS on a laptop."
mk "M1b Data pipeline" "milestone,track:A-ml" "Download WLASL subset, extract landmarks, splits, counts in data/README.md."
mk "M2a Interface (scenario, chat, confidence, settings, consent, themes)" "milestone,track:B-ui" "FR-7, FR-11, FR-12, FR-20..22 with mock data; keyboard + screen reader check."
mk "M2b Sign model training + evaluation" "milestone,track:A-ml" "Top-1/top-5 reported, ONNX <10 MB, feature parity test passes."
mk "M2c Avatar MVP + clip library" "milestone,track:B-ui" "FR-14, FR-16, FR-17 for all vocabulary glosses."
mk "M3 Segmenter + in-browser inference" "milestone,track:A-ml" "Signed sign shows as top-k in UI in <1 s."
mk "M4 Context re-ranker + gloss-to-English + history" "milestone,track:A-ml" "Ablation: sentence accuracy with vs without context."
mk "M5 Integration, confirmation flow, TTS" "milestone" "End-to-end demo: sign, correct, confirm, speak, reply by avatar."
mk "M6 Usability study + personalisation" "milestone" "SUS + task completion in docs/usability_study.md."
mk "M7 Report, presentation, deploy" "milestone" "Live GitHub Pages demo; docs updated."
