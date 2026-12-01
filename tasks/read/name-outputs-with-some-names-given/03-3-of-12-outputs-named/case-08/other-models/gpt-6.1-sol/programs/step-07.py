# WHY: Compare fixed regularized inverse-weight decompositions; all operands are supplied weights or weight-derived directions.
import numpy as np
from scipy.linalg import solve
np.set_printoptions(precision=3,suppress=True,linewidth=160)
desc=np.load("/work/spectral_descriptors.npz")["desc"]
K4=np.zeros((96,96))
for o in range(96):
    K4[o,o//24*24:(o//24+1)*24]=W["conv4_w"][o].sum((1,2))
K4+=np.eye(96)
Ks=[W["fc1_w"],W["conv6_w"].sum((2,3)),W["conv5_w"].sum((2,3)),K4,
    W["conv3_w"].sum((2,3)),W["conv2_w"].sum((2,3))]
A=W["fc2_w"]-W["fc2_w"].mean(0)
saved={}
for lam in [.03,.1,.3,1.,3.,10.]:
    for clipped in [False,True]:
        R=A.copy()
        for K in Ks:
            G=K@K.T
            D=solve(G+lam*np.trace(G)/len(G)*np.eye(len(G)),K,assume_a="pos")
            if clipped:
                R=np.maximum(R,0)
            R=R@D
            R-=R.mean(0,keepdims=True)
            R/=np.maximum(np.sqrt((R*R).mean(1,keepdims=True)),1e-12)
        R/=np.linalg.norm(R,axis=1,keepdims=True)
        saved[f"l{lam}_clip{clipped}"]=R
        print("\nRIDGE",lam,"clip",clipped)
        print("columns: luminosity, R-B, yellow-blue, green, spectral-centroid, high-frequency, low-frequency, horizontal-frequency")
        print(np.round(R@desc,2))
        C=R@R.T
        print("closest to unit1",np.argsort(-C[1])[1:5],"unit2",np.argsort(-C[2])[1:5],
              "unit7",np.argsort(-C[7])[1:5])
print("head product row norms",np.linalg.norm(A@W["fc1_w"],axis=1))
np.savez("/work/inverse_decompositions.npz",**saved)
