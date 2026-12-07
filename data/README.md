# Data

| Source | License / terms | Status | Counts |
|---|---|---|---|
| WLASL | check before use; academic only | not downloaded | TBD |
| How2Sign | check before use | not downloaded | TBD |
| Own recordings | consent form `docs/consent_form.md`; landmarks only | none yet | 0 |

Record final per-class counts here after M1b. Never commit raw video.

## Vocabulary status
`data/vocab/vocab.json` is a **draft of 298 signs** written by hand from healthcare, banking and
everyday-conversation topics. It has **not yet been checked against WLASL**
(`"wlasl_verified": false`). To verify, download `WLASL_v0.3.json` from the WLASL repo
(read its license first) and run:

    python scripts/make_vocab.py --wlasl path/to/WLASL_v0.3.json

The script lists glosses missing from WLASL or with few videos (those need own recordings).
Decide with your team whether to drop them (`--drop-missing`) or record them. Then update the
counts here. Phrase lists in `data/phrases/` are drafts for a domain expert (ideally a Deaf or
ASL-fluent reviewer) to check: the gloss order and the English wording are NOT yet validated.

## Vocabulary check against WLASL v0.3 (8 Dec 2026)
- 263 of 298 draft signs found in WLASL (4 matched after aliasing: HE_SHE=she, WORRIED=worry, LOST=lose, STOLEN=steal; aliases need a visual check).
- 35 not in WLASL: LOOK WELL LITTLE HUNDRED HAND FINGER CHEST LEG KNEE FOOT FEVER RASH BLEED FAINT BROKEN BURN ITCH SWELL CLINIC PHARMACY PILL SHOT AMBULANCE DIET ACCOUNT CREDIT WITHDRAW CASH FEE ID PASSWORD BILL APPLY INCOME JOB
- 9 listed with only 7 videos: VERY FIVE NINE TEN RESTROOM EMERGENCY BANK LOAN MISTAKE
- Counts above are videos *listed* in the JSON. The downloadable count is lower (dead links) and is measured in the next step.
- WLASL terms: academic and computational use only (C-UDA). Raw videos are never committed.
