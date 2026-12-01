# WHY: Test weight-only projection identities and quantify selective attenuation in the repair families.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); f=np.load("/work/families.npz")
A,B,D1,D2,H1,H2=[z[k] for k in ["A","B","D1","D2","H1","H2"]]
for label,D in [("cand1",D1[1]),("C1",f["C1"]),("F1",f["F1"]),("G1",f["G1"])]:
    u,s,v=np.linalg.svd(D,full_matrices=False)
    print("\n",label,"s",s[:6])
    for k in range(min(3,np.sum(s>1e-8))):
        av=A@v[k]
        alpha=-np.dot(s[k]*u[:,k],av)/np.dot(av,av)
        print(k,"projection alpha",alpha,"relative residual",
              np.linalg.norm(s[k]*u[:,k]+alpha*av)/s[k],
              "cos",np.dot(u[:,k],av)/np.linalg.norm(av),
              "bias coord",v[k,-1],"mean weight coord",v[k,:-1].mean())
    print("bias edit norm",np.linalg.norm(D[:,-1]),"nonbias column mean norm",np.linalg.norm(D[:,:-1].mean(axis=1)))
C=f["C2"]
print("\nCandidate2 rowwise common-edit coefficients:",
      np.sum(D2[2]*C,axis=1)/np.sum(C*C,axis=1))
for label,D in [("C2",C),("F2",f["F2"]),("G2",f["G2"])]:
    u,s,v=np.linalg.svd(D,full_matrices=False)
    print("\n",label,"s",s[:8])
    print("row means",D[:,:-1].mean(axis=1))
    print("biases",D[:,-1])
    print("row centered fractions",np.linalg.norm(D[:,:-1]-D[:,:-1].mean(axis=1,keepdims=True),axis=1)/np.linalg.norm(D[:,:-1],axis=1))
    print("first left modes\n",u[:,:3])
    print("right mode cosine to uniform",v[:3,:-1].sum(axis=1)/np.sqrt(128))
