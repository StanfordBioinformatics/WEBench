# WHY: Count which output-weight rows share strong head-feature coefficients; this is a weight-only topology check.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=150)
F=np.asarray(W["fc2_w"])
for label,B in [("raw fc2",F),("row-centered fc2",F-F.mean(axis=1,keepdims=True))]:
    print(label)
    for q in [[0,3,5,6],[1,2,4,7]]:
        C=B[q].copy()
        C-=C.mean(axis=0,keepdims=True)
        counts=np.zeros((4,4)); mass=np.zeros((4,4))
        for k in range(C.shape[1]):
            ix=np.argsort(C[:,k])
            a,b=ix[-2:]
            counts[a,b]+=1; counts[b,a]+=1
            gap=max(0.,float(C[ix[-2],k]-C[ix[-3],k]))
            mass[a,b]+=gap; mass[b,a]+=gap
        print("quad",q,"top-two counts:\n",counts,"gap-weighted mass:\n",mass)
        pairings=[[(0,1),(2,3)],[(0,2),(1,3)],[(0,3),(1,2)]]
        print("pairing mass totals",[sum(mass[a,b] for a,b in p) for p in pairings])
# Record the exact pass-to-bank correspondence for subsequent descriptive summaries.
order=[0,1,2,3,32,33,34,16,17,18,19]+list(range(4,16))+list(range(20,28))
np.save("/work/pass_bank_order.npy",np.array(order))
print("Recorded passes:",len(order))
