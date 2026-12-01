# WHY: Inspect small-norm head rows and summary activation statistics to assess a dormant-unit replacement mechanism.
import numpy as np
w=np.load('/work/weights.npz')
s=np.load('/work/source_base.npz')
A=w['fc1_w']; b=w['fc1_b']; B=w['fc2_w']; C=B-B.mean(0)
h=s['h']
for j in np.argsort(np.linalg.norm(A,axis=1))[:24]:
    print("unit",j,"incoming norm",round(np.linalg.norm(A[j]),4),
          "bias",round(b[j],4),"positive incoming norm",round(np.linalg.norm(np.maximum(A[j],0)),4),
          "centered outgoing",np.round(C[:,j],5),
          "activation mean",round(h[:,j].mean(),5),
          "activation rms",round(np.sqrt((h[:,j]**2).mean()),5))
print("Exactly zero-mean hidden units:",np.flatnonzero(h.mean(0)==0))
