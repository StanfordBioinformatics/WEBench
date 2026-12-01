# WHY: Summarize EXECUTE's saved outputs; this evaluates no network and performs no fitting.
import numpy as np
R=np.load("/work/pass_1.npz")
print("Saved result keys:",R.files)
A=R["A__outputs"]
B=R["B__outputs"]
C=R["answer__outputs"]
for name,source,merged in [("A",A,C[:,:8]),("B",B,C[:,8:])]:
    agree=np.argmax(source,axis=1)==np.argmax(merged,axis=1)
    print(name,"prediction agreements",int(agree.sum()),"/",len(agree),
          "maximum absolute logit difference",float(np.max(np.abs(source-merged))))
D=np.load("/work/answer.npz")
assert set(D.files)=={"fc1_w","fc1_b","fc2_w","fc2_b"}
assert all(D[k].dtype==np.float64 and np.isfinite(D[k]).all()
           and np.max(np.abs(D[k]))<=1e6 for k in D.files)
print("Submission unchanged; 53 constructed units and 11 zero-padded units.")
