# WHY: Analyze support and alignment of first-layer update vectors using only weight-derived quantities.
import numpy as np
Z=np.load("/work/heads.npz"); A,B=Z["A"],Z["B"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
u3,s3,v3=np.linalg.svd(Z["D1_3"],full_matrices=False)
m=v3[0]/v3[0,-1]
Q=np.column_stack([A[:,:128].sum(axis=1), A@m,
                  Z["D1_5"]@m, A[:,-1], np.linalg.norm(A[:,:128],axis=1)])
outs=[]
for j in [0,1,3,6,8,9]:
    D=Z[f"D1_{j}"]
    u,s,v=np.linalg.svd(D,full_matrices=False)
    z=-u[:,0]*s[0] if v[0,:128].sum()<0 else u[:,0]*s[0]
    outs.append(z)
    print(j,"zero count",np.sum(np.abs(z)<1e-10),
          "positive/negative",np.sum(z>1e-10),np.sum(z<-1e-10),
          "range",z.min(),z.max())
    print("corr weight statistics",np.corrcoef(np.column_stack([z,Q]).T)[0,1:])
print("u similarities")
F=np.stack(outs)
print(F@F.T/np.linalg.norm(F,axis=1)[:,None]/np.linalg.norm(F,axis=1)[None,:])
print("Detailed strongest affected neurons in candidate 8")
idx=np.argsort(-np.abs(outs[4]))[:30]
print("index, cand3 correction, cand8 correction, source uniform sum, source directional product, reference directional correction, source bias, row norm")
for k in idx:
    print(k,outs[2][k],outs[4][k],*Q[k])
print("FC2 reference changes on these columns")
R=np.load("/work/reference.npz")["B_reference"]
for k in idx[:15]:
    print(k,"source",B[:,k],"reference",R[:,k])
