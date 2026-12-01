# WHY: Test algebraic compressibility of weight-defined conv6 subsets and their downstream connections.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
d=np.load("/work/decomp.npz")
for p in ["A","B"]:
    v=W[p+"_conv6_w"].reshape(128,-1)
    u,s,vt=np.linalg.svd(v,full_matrices=False)
    c=u[:,0]*s[0]
    if np.median(c)>0: c=-c
    print("\n",p,"full conv6 leading coefficients",np.round(c,3))
    print("sorted coefficients",np.sort(c))
    lin=np.where(d[p+"_conv6_coeff"][:,0]<-.5)[0]
    print("delta<-0.5 subset",len(lin),lin)
    for inds,label in [(lin,"provisional linear"),(np.where(c<-.5)[0],"full leading <-.5")]:
        print(label, len(inds))
        s1=np.linalg.svd(v[inds],compute_uv=False)
        print("conv6 subset sv",s1)
        m=W[p+"_fc1_w"][:,inds]
        print("fc1 restricted sv",np.linalg.svd(m,compute_uv=False))
        print("fc1 restricted row sums",np.round(m.sum(1),3))
    print("full fc1 row norms",np.round(np.linalg.norm(W[p+"_fc1_w"],axis=1),3))
