# WHY: Inspect weight structure to identify exact head-compression mechanisms.
import numpy as np
print("Available arrays:", list(W.keys()))
for name in ("A","B"):
    F=np.asarray(W[name+"_fc1_w"])
    b=np.asarray(W[name+"_fc1_b"])
    O=np.asarray(W[name+"_fc2_w"])
    print("\nHEAD",name)
    print("fc1 range",F.min(),F.max(),"bias range",b.min(),b.max())
    print("row norms",np.round(np.linalg.norm(F,axis=1),3))
    print("negative counts",np.sum(F<0,axis=1))
    print("positive counts",np.sum(F>0,axis=1))
    print("biases",np.round(b,4))
    print("fc2 column norms",np.round(np.linalg.norm(O-O.mean(axis=0),axis=0),3))
    print("fc1 singular values",np.round(np.linalg.svd(np.c_[F,b],compute_uv=False),5))
