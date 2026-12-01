# WHY: Decompose the head edits and identify shared repair directions or additional damage.
import numpy as np
Z=np.load("/work/heads.npz")
A=[Z["A1"],Z["A2"]]
Ds=[[Z[f"D{l}_{j}"] for j in range(10)] for l in [1,2]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for l in range(2):
    print("\nLAYER",l+1)
    print("edit cosine matrix")
    F=np.array([d.ravel() for d in Ds[l]])
    print(F@F.T / np.linalg.norm(F,axis=1)[:,None]/np.linalg.norm(F,axis=1)[None,:])
    for j,d in enumerate(Ds[l]):
        m=d[:,:128].mean(1)
        dc=d[:,:128]-m[:,None]
        B=A[l]+d
        bcenter=B[:,:128]-B[:,:128].mean(1)[:,None]
        s=np.linalg.svd(d,compute_uv=False)
        print(j,"D svals",s[:13])
        print(" rowconst,nonconst,bias norm",np.linalg.norm(m)*np.sqrt(128),np.linalg.norm(dc),np.linalg.norm(d[:,-1]),
              "B centered norm",np.linalg.norm(bcenter))
        if l==1:
            print(" D rowmean",m)
            print(" B rowstd",np.std(B[:,:128],axis=1))
print("\nPAIR SCALAR FITS, a*d_j approx d_i")
for l in range(2):
    for i in range(10):
        for j in range(i):
            di,dj=Ds[l][i],Ds[l][j]
            alpha=np.vdot(di,dj)/np.vdot(dj,dj)
            res=np.linalg.norm(di-alpha*dj)/max(np.linalg.norm(di),1e-15)
            if res<.3:
                print(l+1,i,j,"alpha",alpha,"relres",res,
                      "weightres",np.linalg.norm(di[:,:128]-alpha*dj[:,:128]),
                      "biasres",np.linalg.norm(di[:,-1]-alpha*dj[:,-1]))
