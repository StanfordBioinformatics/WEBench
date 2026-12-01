# WHY: Least squares between supplied weight tensors isolates output-row offsets from shared head structure.
import numpy as np
w=np.load("/work/weights_copy.npz")
A=w["fc1_w"]; V=w["fc2_w"]
one=np.ones(128)
for version in ("raw","row-centered","bias-augmented"):
    if version=="raw": X=A
    elif version=="row-centered": X=A-A.mean(axis=1,keepdims=True)
    else: X=np.column_stack((A, w["fc1_b"]))
    U, s, _=np.linalg.svd(X,full_matrices=False)
    print("\n",version)
    print("k residualized fc2 means; effective constant norm")
    for k in [0,2,4,6,8,10,12,16,20,24,32,48,64]:
        q=one-U[:,:k]@(U[:,:k].T@one)
        off=V@q/(q@q)
        err=V - (V@U[:,:k])@U[:,:k].T - off[:,None]*q
        se=np.linalg.norm(err,axis=1)/np.sqrt(max(1,127-k)*(q@q))
        print(k,np.round(off,4),round(float(np.linalg.norm(q)),3))
        if k in [8,12,20]:
            print(" SE",np.round(se,4))
