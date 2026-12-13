# M3 live test notes (fill in with real observations)

## Behaviour checks
| Date | Device / browser | Did "Signing detected" appear when you started signing? | Did the result appear after you paused? | Delay shown (ms) | Notes |
|---|---|---|---|---|---|
|  |  |  |  |  |  |

## Recognition attempts
| Sign you made | Top guess | Rank of the correct sign (1-5, or "not shown") | Notes |
|---|---|---|---|
|  |  |  |  |

## Segmenter settings (web/src/core/segmenter.ts)
Defaults are first guesses: start 150 ms, rest 450 ms, minimum 300 ms, maximum 4000 ms, motion 0.35 shoulder-widths/s.
Write down any change you make and why (for example "result came too late: rest 450 -> 350").
