# WHY: Resolve exact correction formulas and compare edits on directions supplied by the weights.
import numpy as np
Z=np.load("/work/heads.npz"); A=Z["A"]; B=Z["B"]; D1=Z["D1"]; D2=Z["D2"]
np.set_printoptions(precision=6,suppress=True,linewidth=190)
C=np.eye(12)-np.ones((12,12))/12
merged=np.zeros(12); merged[[0,7,8]]=1
for j in [6,8]:
    X=B+D2[j]
    T=X@np.linalg.pinv(B)
    print("\nB",j,"row transform residual",np.linalg.norm(X-T@B))
    print(T)
    H=np.column_stack([B[:,:128].mean(1),merged,np.ones(12)])
    coef=np.linalg.lstsq(H,D2[j,:,:128].mean(1),rcond=None)[0]
    print("D2 row-mean formula coefficients",coef,"residual",np.linalg.norm(H@coef-D2[j,:,:128].mean(1)))
print("\nCandidate 5/7 non-bias D2 ratios")
for i in range(12):
    x=D2[7,i,:128];y=D2[5,i,:128]
    r=np.vdot(x,y)/np.vdot(x,x)
    print(i,r,np.linalg.norm(y-r*x), "remaining bias delta",D2[5,i,-1]-r*D2[7,i,-1])
dirs={}
for k in [0,2,3,4,7]:
    u,s,v=np.linalg.svd(D1[k],full_matrices=False)
    dirs[str(k)]=v[0]
dirs["uniform"]=np.r_[np.ones(128)/np.sqrt(128),0]
print("\nFirst-edit errors relative to dense 2, projected onto weight-derived directions")
print("columns:",list(dirs))
for j in [-1]+list(range(10)):
    E=-D1[2] if j<0 else D1[j]-D1[2]
    print(j, [round(np.linalg.norm(E@v),5) for v in dirs.values()])
print("\nSource row-mean component optimal removal for dense candidates")
P=np.column_stack([np.tile(A[:,:128].mean(1)[:,None],(1,128)),np.zeros(128)])
for j in [0,2]:
    alpha=-np.vdot(P,D1[j])/np.vdot(P,P)
    print(j,alpha,np.linalg.norm(D1[j]+alpha*P))
print("\nPairwise source incoming/outgoing row correction alignment with dense 2")
for j in [0,1,3,4,5,6,7,8,9]:
    q=np.einsum("ij,ij->i",D1[j],D1[2])
    norms=np.linalg.norm(D1[j],axis=1)*np.linalg.norm(D1[2],axis=1)
    valid=norms>1e-10
    print(j,"A edit row cos quantiles",np.quantile(q[valid]/norms[valid],[0,.25,.5,.75,1]))
