# WHY: Recheck weight-space alignment with a fixed class-centered rank, avoiding a spurious gain from adding a basis direction.
import numpy as np
from scipy.optimize import minimize_scalar
d=np.load("/work/source_head.npz"); A=d["A"]
v=np.load("/work/provisional_output.npz"); Br=v["B"]; gate=v["gate"]; er=v["error"]
J=np.eye(12)-np.ones((12,12))/12
H=Br.T@J
Ac=A-A.mean(1,keepdims=True)
deriv=gate*(1-np.tanh(er/.15)**2)
M=np.asarray(W["mislabel_matrix"]); C=np.eye(12)-M
rng=np.random.default_rng(48)
perms=[rng.permutation(12) for _ in range(100)]
for gs in [False,True]:
    HH=H*(np.sqrt(gate[:,None]) if gs else 1)
    N=np.c_[np.ones(128),1-gate,deriv*(H@C.T).sum(1)]
    def ev(lam,CC,ret=False):
        P=deriv[:,None]*(HH@CC.T)@J
        Z=np.c_[HH-lam*P,N]
        coef=np.linalg.lstsq(Z,Ac,rcond=1e-8)[0]
        loss=np.sum((Ac-Z@coef)**2)
        return (loss,lam*P@coef[:12]) if ret else loss
    grid=np.linspace(-.5,.6,111)
    vals=np.array([ev(x,C) for x in grid])
    opt=grid[np.argmin(vals)]
    optloss,edit=ev(opt,C,True)
    print("gate H",gs,"lambda",opt,"loss",optloss,"zero",ev(0,C),"RMS edit",np.sqrt(np.mean(edit**2)))
    ctrl=[]
    for perm in perms:
        CC=C[np.ix_(perm,perm)]
        vv=np.array([ev(x,CC) for x in grid[::5]])
        ii=np.argmin(vv)
        ctrl.append([grid[::5][ii],ev(0,CC)-vv[ii]])
    print("controls lambda/improvement quantiles",np.quantile(ctrl,[.05,.25,.5,.75,.95],axis=0))
    print("grid selected",[(float(grid[k]),float(vals[k])) for k in range(0,len(grid),10)])
