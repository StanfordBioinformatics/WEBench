# WHY: Separate shared suppression from group-specific receiver shifts, and measure how much each correction changes intact donor contrasts.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/geometry.npz")
A=z["A"]; B=z["B"]; H=z["H"]; K=z["K"]; G=z["G"]
S=H@B; C=(np.eye(12)-G)@B
Pk=K.T@np.linalg.inv(K@K.T)@K
s=B.mean(0)
P0=np.outer(s,s)/(s@s)
Ps=S.T@np.linalg.inv(S@S.T)@S
models={
    "global": B-C@P0,
    "merge_only": B-Pk@B@Ps,
    "hybrid": B-C@P0-Pk@B@(Ps-P0),
    "full_group": B-C@Ps,
}
print("Merge projection energy, common and additional group directions\n",
      np.column_stack([np.sum((K@B@P0)**2,axis=1),np.sum((K@B@(Ps-P0))**2,axis=1)]))
print("Donor-only projection energy common/additional",np.linalg.norm((C-Pk@B)@P0)**2,np.linalg.norm((C-Pk@B)@(Ps-P0))**2)
e=np.ones(129)/np.sqrt(129)
for name,Bt in models.items():
    Dc=(K@Bt)[:,:128]
    Sc=(H@Bt)[:,:128]
    L=Dc.T@np.linalg.inv(Dc@Dc.T)@Dc
    q,_=np.linalg.qr(np.column_stack([e,A.T@Sc.T]))
    At=A-L@A@q@q.T
    print("\n",name,"B edit norm",np.linalg.norm(Bt-B),"A edit norm",np.linalg.norm(At-A))
    print("B row means",Bt[:,:128].mean(1))
    print("Merge Gram\n",Dc@Dc.T)
    print("Retained within-group norms",np.linalg.norm((np.eye(12)-G)@Bt,axis=1))
    print("Composite within-group norms",np.linalg.norm((np.eye(12)-G)@Bt[:,:128]@At,axis=1))
    print("Composite within-group row means",((np.eye(12)-G)@Bt[:,:128]@At).mean(1))
np.savez("/work/second_layer_designs.npz",**models)
