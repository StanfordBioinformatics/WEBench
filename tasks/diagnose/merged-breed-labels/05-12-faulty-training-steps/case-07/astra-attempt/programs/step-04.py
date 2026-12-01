# WHY: Project fc2 weights away from structural directions in fc1 to distinguish broad shifts from learned class-specific structure.
import numpy as np
D=np.load("/work/head.npz")
A,a,V,b=[D[k] for k in ("A","a","V","b")]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for name,B in [
    ("raw fc1",A),
    ("fc1 input-centered",A-A.mean(1,keepdims=True)),
    ("fc1 with mean and bias directions removed",A-np.outer(a,np.linalg.lstsq(a[:,None],A,rcond=None)[0][0])),
]:
    U,s,T=np.linalg.svd(B,full_matrices=False)
    print("\n",name)
    for k in [0,2,4,6,8,10,12,16,24,32]:
        ones=np.ones(128)
        q=ones-U[:,:k]@(U[:,:k].T@ones)
        shift=V@q/(q@q)
        R=V-(V@U[:,:k])@U[:,:k].T-shift[:,None]*q
        se=np.sqrt(np.sum(R**2,axis=1)/(127-k)/(q@q))
        print("k",k,"qnorm",np.linalg.norm(q),"shift",shift)
        if k in [6,10,16]:
            print("   se",se)
print("\nClass-weight asymmetry by weight quantiles")
for q in [.01,.05,.1,.2,.3,.4]:
    print(q,(np.quantile(V,q,axis=1)+np.quantile(V,1-q,axis=1))/2)
