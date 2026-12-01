# WHY: Summarize already-returned EXECUTE outputs; no network is run or fitted.
import numpy as np

with np.load("/work/pass_1.npz") as result:
    source = result["source__outputs"]
    target = result["answer__outputs"]
    print("Pass 1 maximum absolute logit error:",
          float(np.max(np.abs(source - target))))
    print("Pass 1 class agreement:",
          int(np.sum(source.argmax(axis=1) == target.argmax(axis=1))),
          "/", len(source))
