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
