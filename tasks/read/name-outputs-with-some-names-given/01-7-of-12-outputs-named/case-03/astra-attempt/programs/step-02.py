# WHY: Compare output units using several weight-only head representations, without computing activations.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.asarray(W["fc2_w"],float)
B=np.asarray(W["fc1_w"],float)
unknown=[3,6,7,9,11]
def report(name,X):
    C=X@X.T
    C=C/np.sqrt(np.outer(np.diag(C),np.diag(C)))
    print("\n"+name)
    print("Rows: unknown units",unknown,"; columns: all units 0..11")
    print(C[unknown])
    for u in unknown:
        order=np.argsort(-C[u])
        print(u,[(int(v),round(float(C[u,v]),3)) for v in order if v!=u][:6])
report("Centered output rows", A-A.mean(axis=0))
report("Positive output weights", np.maximum(A,0))
report("Head weight product", A@B)
report("Centered head weight product", (A-A.mean(axis=0))@B)
report("Output weights times positive fc1 weights", A@np.maximum(B,0))
print("\nfc1 row norms:",np.quantile(np.linalg.norm(B,axis=1),[0,.1,.5,.9,1]))
print("fc1 biases:",np.quantile(W["fc1_b"],[0,.1,.5,.9,1]))
