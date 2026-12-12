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
