# WHY: Rank class pairs by how well their downstream weight directions explain conv5's anomalous bias–kernel relation; no examples or network behavior are used.
import numpy as np, itertools
from scipy.optimize import lsq_linear
w=np.load("/work/weights.npz")
F=w["fc2_w"]-w["fc2_w"].mean(0); A=w["fc1_w"]
C=w["conv6_w"][:,:,:,0]; B=w["conv5_w"][:,:,0,:]
p=np.array([5,6,7,8,7,6,5])/8
M=B@p; b=w["conv5_b"]
X=np.c_[M,-np.ones(128)]
Q=np.eye(128)-X@np.linalg.pinv(X)
r=Q@b
np.set_printoptions(precision=4,suppress=True,linewidth=180)
variants={}
variants["linear"]=(F@A)@(C@p)
variants["positive_fc2"]=(np.maximum(F,0)@A)@(C@p)
variants["positive_fc2_fc1"]=np.maximum(np.maximum(F,0)@A,0)@(C@p)
variants["positive_all"]=np.maximum(variants["positive_fc2_fc1"],0)
variants["positive_last"]=np.maximum(variants["linear"],0)
variants["gated_fc1"]=(F*(F>0))@A@(C@p)
all_results=[]
for tag,U in variants.items():
    U=U/np.linalg.norm(U,axis=1,keepdims=True)
    V=Q@U.T
    print("\n",tag,"projected cos with residual", (r@V)/(np.linalg.norm(r)*np.linalg.norm(V,axis=0)))
    ranking=[]
    for pair in itertools.combinations(range(12),2):
        v=V[:,pair]
        coef=lsq_linear(v,-r,bounds=(0,np.inf),tol=1e-10).x
        err=np.linalg.norm(r+v@coef)
        ranking.append((err,pair,coef))
    ranking.sort(key=lambda x:x[0])
    print("unrestricted kernel coefficients, best pairs:",[(round(e,4),pair,np.round(co,3)) for e,pair,co in ranking[:8]])
    ranking2=[]
    for pair in itertools.combinations(range(12),2):
        Z=np.c_[X,U[list(pair)].T]
        lower=np.r_[np.zeros(96),-np.inf,0.,0.]
        sol=lsq_linear(Z,-b,bounds=(lower,np.inf),tol=1e-9,max_iter=300).x
        err=np.linalg.norm(b+Z@sol)
        ranking2.append((err,pair,sol[-2:],np.quantile(sol[:96],[0,.5,1])))
    ranking2.sort(key=lambda x:x[0])
    print("nonnegative kernel coefficients, best pairs:",[(round(e,4),pair,np.round(co,3),np.round(q,3)) for e,pair,co,q in ranking2[:8]])
    all_results.append((tag,ranking,ranking2))
np.savez("/work/bias_directions.npz", **variants, M=M, b=b, Q=Q)
