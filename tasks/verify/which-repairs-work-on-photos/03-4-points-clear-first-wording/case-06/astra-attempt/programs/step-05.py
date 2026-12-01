# WHY: Identify exact row-mixing damage and analyze weight-space directions associated with the relabelling groups.
import numpy as np
H=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A,B,As,Bs,D1,D2=[H[k] for k in ["A","B","As","Bs","D1","D2"]]
AH,BH,R1,R2,C,CG=[R[k] for k in ["AH","BH","R1","R2","C","CG"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for p,q in [(0,10),(4,9)]:
    v=Bs[2,p,:-1]-Bs[2,q,:-1]
    beta=np.dot(Bs[7,p,:-1]-Bs[2,p,:-1],v)/np.dot(v,v)
    resid=Bs[7,p,:-1]-Bs[2,p,:-1]-beta*v
    print("row pair",p,q,"beta",beta,"resid",np.linalg.norm(resid),"pair sum diff",np.linalg.norm((Bs[7,p]+Bs[7,q]-Bs[2,p]-Bs[2,q])[:-1]))
    # Infer the pre-bias rows from the mixing equation where possible.
    if p==0:
        b0=(Bs[7,p,-1]+beta*Bs[2,q,-1])/(1+beta)
        print("implied undamaged row0 bias",b0,"candidate2 extra bias",Bs[2,p,-1]-b0)
for j in [0,1,2,4,5,7,9]:
    print("\nCAND",j)
    u,s,v=np.linalg.svd(C@D2[j],full_matrices=False)
    print("centered D2 singular values",s)
    print("top left modes\n",u[:,:3])
    print("top right modes: sums, last, min, max")
    for x in v[:3]:
        print(x[:-1].sum(),x[-1],x[:-1].min(),x[:-1].max())
    print("right mode cosine to reference delta2 modes")
    ur,sr,vr=np.linalg.svd(C@R2,full_matrices=False)
    print(v[:3]@vr[:3].T)
# A weight-derived positive input direction common to candidates 0,3,8.
u,s,v=np.linalg.svd(D1[3],full_matrices=False)
direction=v[0]*np.sign(v[0].sum())
print("\nWeight products with shared fc1 edit direction:")
print("source/reference norms",np.linalg.norm(A@direction),np.linalg.norm(AH@direction))
for j in range(10):
    print(j,"difference to reference along direction",np.linalg.norm((As[j]-AH)@direction),
          "shift norm",np.linalg.norm(D1[j]@direction),
          "shift cosine to reference shift",np.dot(D1[j]@direction,R1@direction)/(np.linalg.norm(D1[j]@direction)*np.linalg.norm(R1@direction)))
