# WHY: Check identifiability and stability of the proposed correction using only weight geometry and alternative label-map algebra.
import numpy as np
from scipy.special import softmax
from itertools import combinations
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]
B0=np.load("/work/calibration.npz")["B0"]
rem=np.array([2,5,7,9,10,11]); cats=np.array([0,1,3,6]); tar=np.array([4,8])
F=np.load("/work/first_layer_model.npz")
raw=F["raw"]; drift=F["drift"]; D=F["D"]
strength=B0.std(0)-B0.std(0).mean()
for label,H in [
    ("strength only",np.c_[np.ones(128),strength]),
    ("linear output weights",np.c_[np.ones(128),strength,B0.T]),
    ("linear and quadratic output weights",np.c_[np.ones(128),strength,B0.T,(B0*B0).T]),
]:
    u,s,_=np.linalg.svd(H,full_matrices=False)
    Q=u[:,s>s[0]*1e-10]
    pr=lambda x: x-Q@(Q.T@x)
    x=pr(raw); y=pr(A.mean(1))
    slope=x@y/(x@x)
    sigma=np.linalg.norm(y-slope*x)/np.sqrt(128-Q.shape[1]-1)
    print("Partial shared coefficient",label,slope,"SE",sigma/np.linalg.norm(x))
Ac=A-A.mean(1,keepdims=True)
C=(B0-B0.mean(0))@Ac; C/=np.sqrt(np.mean(C*C))
Bm=(B+B0)/2; classes=np.r_[rem,cats]; q=softmax(10*B0,axis=0)[classes].T
H=np.c_[np.ones(128),strength,B0.T,raw,(B0*B0).T]
u,s,_=np.linalg.svd(H,full_matrices=False); Q=u[:,s>s[0]*1e-10]
P=lambda Z:Z-Q@(Q.T@Z)
PA=P(Ac); tau=float(F["tau"]); noise=.3
rows=[]
for group4 in combinations(range(6),3):
    match=np.full(6,8); match[list(group4)]=4
    d=np.r_[Bm[match]-Bm[rem],.4*(Bm[cats]-Bm[tar].mean(0))].T
    m=(q*d).sum(1); v=(q*d*d).sum(1); den=np.sqrt(m*m+noise*v+1e-12)
    L=tau*noise*q*(v[:,None]*d-m[:,None]*d*d)/(den[:,None]**3)
    Dalt=L@C[classes]; PD=P(Dalt)
    eta=np.sum(PA*PD)/np.sum(PD*PD)
    # Signed standardized inner product, only a weight-association statistic.
    association=np.sum(PA*PD)/np.linalg.norm(PD)
    actual=np.array_equal(match,np.array([8,4,8,4,8,4]))
    rows.append((association,eta,tuple(rem[list(group4)]),actual))
for row in sorted(rows,reverse=True):
    print("pairing weight association, eta, breeds sent to 4, actual:",row)
edit=drift[:,None]+.32*D
print("Proposed fc1 weight reversal RMS",np.sqrt(np.mean(edit*edit)),
      "range",edit.min(),edit.max(),"rank",np.linalg.matrix_rank(edit))
print("row means before/after",A.mean(),(A-edit).mean())
print("fc1 singular values before",np.linalg.svd(A,compute_uv=False)[:12])
print("fc1 singular values after",np.linalg.svd(A-edit,compute_uv=False)[:12])
