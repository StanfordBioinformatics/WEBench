# WHY: Analyze edit coordinates, provably dead head units, and alignments using only weights.
import numpy as np
F=W['fc2_w']; A=W['fc1_w']; a=W['fc1_b']
cs=[15,19,2,17,16,0,3,14,6,10]
dead=(A.max(axis=1)<=0)&(a<=0)
print("fc1 biases",np.round(a,4))
print("fc1 row norms",np.round(np.linalg.norm(A,axis=1),4))
print("provably dead",np.where(dead)[0])
print("fc1 positive fractions",np.round((A>0).mean(axis=1),3))
print("fc1 sv",np.linalg.svd(A,compute_uv=False)[::8])
print("conv6 biases",np.round(W['conv6_b'],3))
for j,c in enumerate(cs):
    D=W[f'edit{j}_dw']
    print("\nedit",j)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        d=D[r]; inds=np.argsort(abs(d))[-12:][::-1]
        proj=F.T@np.linalg.lstsq(F.T,d,rcond=None)[0]
        print("row",r,"top (coordinate, value, fc1bias, positive fraction)")
        print([(int(k),round(d[k],4),round(a[k],4),round(np.mean(A[k]>0),3)) for k in inds])
        print("dot own/target/ones/bias", d@F[r], d@F[c],d.sum(),d@a)
        print("fc2 cosines",np.round(F@d/(np.linalg.norm(F,axis=1)*np.linalg.norm(d)),3))
        print("relative residual from fc2 row span",np.linalg.norm(d-proj)/np.linalg.norm(d))
