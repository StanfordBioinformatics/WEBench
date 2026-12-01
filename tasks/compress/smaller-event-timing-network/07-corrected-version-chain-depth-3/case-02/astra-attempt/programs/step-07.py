# WHY: Compare only outputs returned by EXECUTE and summarize observed events.
import numpy as np
src_file = np.load("/work/pass_1.npz")
tgt_file = np.load("/work/pass_2.npz")
print("Saved result keys:", src_file.files, tgt_file.files)
src = src_file["source__outputs"]
tgt = tgt_file["answer__outputs"]
print("Maximum absolute error by starting state and output:")
print(np.max(np.abs(src-tgt), axis=1))
print("Bitwise-equal numerical values:", np.array_equal(src, tgt))
baseline = W["c"]
for sample in range(src.shape[0]):
    for output in range(4):
        events = np.flatnonzero(src[sample,:,output] != baseline[output])
        print("start", sample, "output", output,
              "observed event count", len(events),
              "first event indices", events[:5].tolist(),
              "observed values", np.unique(src[sample,:,output]).tolist())
