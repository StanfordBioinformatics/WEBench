# WHY: Identify weight-space projection and class-mixing mechanisms without evaluating any network.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A1=np.column_stack((W["fc1_w"],W["fc1_b"]))
A2=np.column_stack((W["fc2_w"],W["fc2_b"]))
D1=[W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)]
D2=[W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)]
for j in [0,3,5,8,9]:
    u,s,vt=np.linalg.svd(D1[j],full_matrices=False)
    v=vt[0]
    av=A1@v
    print("CAND",j,"D1 projection coefficient",np.dot(u[:,0]*s[0],av)/(av@av),
          "projection cosine",np.dot(u[:,0],av)/np.linalg.norm(av),
          "source/delta inner-product ratio",np.sum(A1*D1[j])/np.sum(D1[j]**2))
    if j in [0,3]:
        if v[:128].sum()<0: v=-v
        print("input direction",v)
        print("left shift",D1[j]@v)
        print("source projected",A1@v)
for j in range(10):
    print("CAND",j,"fc1 delta/source inner ratio",np.sum(A1*D1[j])/np.sum(D1[j]**2))
    X=D2[j]@np.linalg.pinv(A2)
    resid=D2[j]-X@A2
    print("fc2 class-mixing relative residual",np.linalg.norm(resid)/np.linalg.norm(D2[j]))
    if j in [4,5,9]:
        print("mix",X)
    for k in [0,3,4,5,6,7,8,9]:
        if k>=j: continue
        a=np.sum(D1[j]*D1[k])/np.sum(D1[k]**2)
        r=np.linalg.norm(D1[j]-a*D1[k])/np.linalg.norm(D1[j])
        if r<0.05: print("fc1 proportional",k,"factor",a,"relresid",r)
        a=np.sum(D2[j]*D2[k])/np.sum(D2[k]**2)
        r=np.linalg.norm(D2[j]-a*D2[k])/np.linalg.norm(D2[j])
        if r<0.05: print("fc2 proportional",k,"factor",a,"relresid",r)
