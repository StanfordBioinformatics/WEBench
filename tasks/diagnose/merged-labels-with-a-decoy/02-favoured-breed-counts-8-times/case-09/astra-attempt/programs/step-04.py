# WHY: Project fc2 weights away from dominant fc1 weight directions; this is a weight-only decomposition, not activation analysis.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=200)
A=np.asarray(W["fc1_w"]); V=np.asarray(W["fc2_w"])
for variant,T in [
    ("raw fc1",A),
    ("fc1 input-centered",A-A.mean(1,keepdims=True)),
    ("fc1 with bias",np.column_stack([A,W["fc1_b"]]))]:
    U,S,_=np.linalg.svd(T,full_matrices=False)
    one=np.ones(128)
    print("\n",variant)
    for k in [0,2,3,4,5,6,7,8,10,12,16,24,32]:
        t=one-U[:,:k]@(U[:,:k].T@one)
        m=V@t/(t@t)
        r=V-(V@U[:,:k])@U[:,:k].T-m[:,None]*t
        se=r.std(1)/np.sqrt(t@t)
        print("rank",k,"constant residual norm",round(np.linalg.norm(t),3),"shift",m)
        if k in [6,10]:
            print("residual sd",r.std(1),"nominal shift SE",se)
