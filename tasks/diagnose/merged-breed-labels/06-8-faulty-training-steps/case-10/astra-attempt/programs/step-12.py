# WHY: Check output-offset rankings with regularized weight projections rather than a chosen singular-value cutoff.
import numpy as np
z=np.load("/work/weights_copy.npz"); A=z["fc1_w"]; B=z["fc2_w"]
for form in ["fc1_centered","fc1_full","frozen_full","frozen_sum"]:
    if form=="fc1_centered":T=A-A.mean(1,keepdims=True)
    elif form=="fc1_full":T=A
    else:
        C=z["conv6_w"].reshape(128,128,7)
        C=C.reshape(128,-1) if form=="frozen_full" else C.sum(2)
        U,s,_=np.linalg.svd(C,full_matrices=False)
        # Spectrally emphasize the frozen trunk's stronger directions.
        T=A@(U*np.sqrt(np.maximum(s*s-np.median(s*s),0)))
        T*=np.linalg.norm(A)/np.linalg.norm(T)
    U,s,_=np.linalg.svd(T,full_matrices=False)
    print("\n",form)
    for lam in [.03,.1,.3,.6,1.,2.,4.]:
        w=s*s/(s*s+lam)
        v=np.ones(128)-U@(w*(U.T@np.ones(128)))
        v/=v.sum()
        print(lam,"effdim",round(w.sum(),1),"offset",np.round(B@v,5))
