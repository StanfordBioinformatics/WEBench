# WHY: Compare explicit breed-weight analogies and solve a weight-only equal-radius geometry problem.
import numpy as np
from scipy.optimize import minimize, LinearConstraint, Bounds
A=np.asarray(W["fc2_w"],dtype=float)
b=np.asarray(W["fc2_b"],dtype=float)
m=A.mean(0)
V=A-m
n2=np.sum(V*V,axis=1)
U,s,VT=np.linalg.svd(V,full_matrices=False)
rank=np.sum(s>1e-10)
E=VT[:rank]
rhs=(U[:,:rank].T @ (-0.5*(n2-n2.mean())))/s[:rank]
c0=E.T@rhs
null_ones=np.ones(128)-E.T@(E@np.ones(128))
lb=-V.min(0)
print("minimum-norm equal-radius translation:",np.linalg.norm(c0),np.min(c0),np.max(c0))
print("null-space ones range:",null_ones.min(),null_ones.max())
t=max(0., np.max((lb-c0)/null_ones)) if null_ones.min()>0 else 2.
x0=c0+t*null_ones
opt=minimize(lambda x:0.5*np.dot(x,x), x0, jac=lambda x:x,
             constraints=[LinearConstraint(E,rhs,rhs)],
             bounds=Bounds(lb,np.full(128,np.inf)),
             method="SLSQP", options={"ftol":1e-12,"maxiter":1000})
assert opt.success, opt.message
c=opt.x
Q=V+c
R=np.sqrt(np.mean(np.sum(Q*Q,axis=1)))
print("positive equal-radius translation norm",np.linalg.norm(c),"radius",R)
print("translation quantiles",np.quantile(c,[0,.1,.5,.9,1]))
print("radius spread",np.ptp(np.linalg.norm(Q,axis=1)),"minimum translated coordinate",Q.min())
def coeff(terms):
    z=np.zeros(20)
    for i,v in terms: z[i]+=v
    return z
formulas={
    "red_gray_spitz":coeff([(12,1),(0,.6),(5,-.6),(17,.3),(6,-.3)]),
    "spitz_warm_060":coeff([(12,.7),(17,.3),(0,.2),(5,-.2),(13,.2),(15,-.2),(8,.2),(6,-.2)]),
    "spitz_warm_090":coeff([(12,.7),(17,.3),(0,.3),(5,-.3),(13,.3),(15,-.3),(8,.3),(6,-.3)]),
    "spitz_cat_color":coeff([(12,.7),(17,.3),(0,.5),(5,-.5)]),
    "spitz_brown_longcoat":coeff([(12,.6),(17,.4),(13,.5),(15,-.5)]),
}
for name,z in formulas.items():
    v=z@V
    q=v+c
    qpos=np.maximum(q,0)
    qnew=R*qpos/np.linalg.norm(qpos)
    vn=qnew-c
    cos=(V@vn)/(np.linalg.norm(V,axis=1)*np.linalg.norm(vn))
    idx=np.argsort(-cos)[:7]
    print(name,"sum",z.sum(),"raw norm",np.linalg.norm(v),
          "negative coordinates",np.sum(q<0),
          "translated/normed norm",np.linalg.norm(vn),
          "row sum raw/final",v.sum(),vn.sum(),
          "cosines",[(int(i),round(cos[i],3)) for i in idx])
np.savez("/work/head_geometry.npz",mean=m,center=c,radius=R,
         **{k:v for k,v in formulas.items()})
