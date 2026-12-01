# WHY: Inspect cross-layer weight covariance to assess whether further fc1 spectral editing is justified.
import numpy as np
z=np.load("/work/head_original.npz"); A=z["A"][:,:128]
p=np.load("/work/proposed_components.npz"); Ar=p["Ap"][:,:128]
F=np.asarray(W["conv6_w"]).reshape(128,-1)
Fm=np.asarray(W["conv6_w"]).mean((2,3))
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for name,C in [('full conv6 filters',F),('spatial-mean conv6 filters',Fm)]:
    U,s,_=np.linalg.svd(C,full_matrices=False)
    ua,sa,va=np.linalg.svd(Ar,full_matrices=False)
    print(name,"singular values",s[:20])
    for k in [3,6,12,24]:
        overlap=np.linalg.svd(va[:k]@U[:,:k],compute_uv=False)
        print("top subspaces",k,"overlap",overlap)
    print("fc1 energy in conv6 modes",np.sum((Ar@U[:,:20])**2,axis=0))
    e=np.ones(128)/np.sqrt(128)
    print("uniform direction conv6 energy",np.linalg.norm(e@C)**2,
          "average directional energy",np.sum(C*C)/128)
    print("covariance cosine",
          np.sum((Ar.T@Ar)*(C@C.T))/np.linalg.norm(Ar.T@Ar)/np.linalg.norm(C@C.T))
print("Row-mean correction changes incoming Gram by",np.linalg.norm(Ar.T@Ar-A.T@A))
