# WHY: Compute gauge-invariant class-contrast and path-weight comparisons to the shared reference head.
import numpy as np
H=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A,B,As,Bs,D1,D2=[H[k] for k in ["A","B","As","Bs","D1","D2"]]
AH,BH,R1,R2,C,CG=[R[k] for k in ["AH","BH","R1","R2","C","CG"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
# Homogeneous linear weight products (no input vector or nonlinear activation is used).
def product(a,b):
    z=b[:,:-1]@a
    z[:,-1]+=b[:,-1]
    return z
PH=C@product(AH,BH)
P0=C@product(A,B)
print("reference/source centered product norms",np.linalg.norm(PH),np.linalg.norm(P0))
for j in range(10):
    p=C@product(As[j],Bs[j])
    co=np.sum(p*PH)/(np.linalg.norm(p)*np.linalg.norm(PH))
    # Signed per-neuron path weights; compare directly, retaining the hidden-neuron index.
    th=(C@BH)[:,:-1,:,None] if False else (C@BH)[:,:-1,None]*AH[None,:,:]
    t=(C@Bs[j])[:,:-1,None]*As[j][None,:,:]
    print(j,"product norm,dist,cos",np.linalg.norm(p),np.linalg.norm(p-PH),co,
          "path dist",np.linalg.norm(t-th),
          "row product cos",np.sum(p*PH,axis=1)/(np.linalg.norm(p,axis=1)*np.linalg.norm(PH,axis=1)))
for name,d in [("edit0",D2[0]),("rollback",R2)]:
    _,s,v=np.linalg.svd(C@d,full_matrices=False)
    v=v[0]*np.sign(v[0,:-1].sum())
    print("\nClass coefficients on",name,"weight-derived right singular direction")
    for label,b in [("source",B),("reference",BH)]+[(str(j),Bs[j]) for j in range(10)]:
        print(label,np.round(C@b@v,4))
# fc1 delta relationships to source and reference rows, independently of inputs.
for j in range(10):
    cos=np.sum(As[j]*AH,axis=1)/(np.linalg.norm(As[j],axis=1)*np.linalg.norm(AH,axis=1))
    print("fc1 rowcos",j,np.quantile(cos,[0,.1,.25,.5,.75,.9,1]))
