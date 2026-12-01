# WHY: Summarize edit signs on each breed's seven strongest positive class features and save the inferred verdicts.
import numpy as np
A = W["fc2_w"]
classes = [3,9,19,8,13,14,17,12,15,1]
raises = np.empty(10, dtype=np.float64)
for j,c in enumerate(classes):
    idx = np.argsort(A[c])[-7:][::-1]
    delta = W[f"edit{j}_dw"][c,idx]
    score = np.dot(A[c,idx], delta)
    raises[j] = float(score > 0)
    print("edit",j,"features",idx.tolist(),
          "coefficients",np.round(delta,6).tolist(),
          "alignment",float(score),"verdict",raises[j])
print("raises:", raises)
assert np.all((raises==0)|(raises==1))
np.savez("/work/answer.npz", raises=raises)
