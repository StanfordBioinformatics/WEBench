# WHY: Check the magnitude of outputs from PCA candidate (pass 7) to see if they explode.
import numpy as np
pass7 = np.load('/work/pass_7.npz')
cand = pass7['answer_pca__outputs']
A_true = pass7['A__outputs']
print("PCA cand min, max:", cand.min(), cand.max())
print("A true min, max:", A_true.min(), A_true.max())
print("PCA cand mean:", cand.mean(), "std:", cand.std())
print("A true mean:", A_true.mean(), "std:", A_true.std())
