# weightlearn/hunt-w7-adapt-wear

Adapt a wearable-sensor person-identification ReLU MLP 96-256-256-10 (trained on hidden clean recordings) to a new wrist device with private heart-rate calibration, smoothing/lag, step sensitivity/saturation, missing-bin fill and unaligned windows, from only 50 labelled deployment windows: emit all 93,450 weights; graded on hidden shifted test windows against an oracle fine-tuned on the full hidden shifted training set.

Exported from /workspace/WEBench/wsp_bench/runs_hunt/web7/w7_adapt_wear (w7_adapt_wear); see instruction.md.
