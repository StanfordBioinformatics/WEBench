# WHY: Fit a structured algebraic factorization to weight Gram matrices to assess confusion-cycle geometry.
import numpy as np, itertools
from scipy.optimize import least_squares
np.set_printoptions(precision=4,suppress=True,linewidth=160)
cats=[0,1,3,5]; dogs=[2,4,6,7]
H=np.eye(8)-np.ones((8,8))/8
A=H@np.asarray(W['fc2_w']); B=np.asarray(W['fc1_w'])
targets=[A@A.T,(A@B)@(A@B).T]
targets=[G/np.trace(G)*7 for G in targets]
schemes=[]
for pd in itertools.permutations(dogs):
    for pc in itertools.permutations(cats):
        s=np.empty(8,int); s[cats]=pd; s[dogs]=pc
        cycles=[]; visited=set()
        for i in range(8):
            if i in visited: continue
            cyc=[]; j=i
            while j not in visited:
                visited.add(j); cyc.append(j); j=int(s[j])
            cycles.append(cyc)
        if any(len(c) not in (2,4) for c in cycles): continue
        schemes.append((s,cycles))
print('valid directed schemes',len(schemes))
res=[]
for s,cycles in schemes:
    q=len(cycles)
    cycle_id=np.zeros(8,int)
    for ci,c in enumerate(cycles): cycle_id[c]=ci
    def residual(z):
        r=z[:q]
        L=np.eye(8); L[s,np.arange(8)]+=r[cycle_id]
        L=H@L
        R=[]
        for ti,G in enumerate(targets):
            off=q+ti*9
            v=z[off:off+8]; noise=z[off+8]
            R.append(((L*v)@L.T+noise*H-G).ravel())
        return np.concatenate(R)
    z=np.r_[np.full(q,.25),np.tile(np.r_[np.full(8,.6),.25],2)]
    lo=np.zeros_like(z); hi=np.full_like(z,8.); hi[:q]=.85
    fit=least_squares(residual,z,bounds=(lo,hi),max_nfev=100,ftol=1e-7,xtol=1e-7,gtol=1e-7)
    res.append((float(fit.fun@fit.fun),s.copy(),cycles,fit.x))
res.sort(key=lambda x:x[0])
for loss,s,cyc,z in res[:25]:
    print('loss',round(loss,5),'cycles',cyc,'ratios',np.round(z[:len(cyc)],3),'vD',np.round(z[len(cyc)+9:len(cyc)+17],3))
np.savez('/work/gram_cycle_fits.npz',loss=np.array([r[0] for r in res]),sigma=np.array([r[1] for r in res]))
