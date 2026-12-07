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
