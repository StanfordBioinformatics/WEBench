# WHY: Check analytic inverse edits against the known sign of suppressed-label Adam updates.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
D=np.load("/work/analytic_basis.npz")
DA=D["DA"]; C=D["C"]; L=D["L"]
un=np.array([1,2,7,10]); bad=np.array([0,4,5,6,8,11])
# Stated conservative design: small hidden-layer reversal and partial group unmixing.
Ar=A+.15*DA
strength=np.zeros(12); strength[[0,5,6]]=.10; strength[[4,8,11]]=.18
mix=L@np.diag(strength)@C
Bu=B+mix
s=Ar.sum(1); r=np.linalg.norm(Ar,axis=1)
q=(s+np.sqrt(s*s+(2.1*r)**2))/2; q/=q.mean()
v=.5*(1+s/np.sqrt(s*s+(2.1*r)**2))
Cc=Bu-Bu.mean(0); P=Cc-np.outer(Cc@v/(v@v),v)
z=np.sum(P*P,1); y=Bu@q/(v@q)
coef=np.linalg.lstsq(np.c_[np.ones(4),z[un]],y[un],rcond=None)[0]
shift=coef[0]+coef[1]*z-y; shift[un]=0
delta=mix+np.outer(shift,v)
print("balancing amplitudes:",shift)
print("weight-change quantiles by class:",np.quantile(delta,[0,.05,.25,.5,.75,.95,1],axis=1).T)
print("suppressed negative-entry counts:",(delta[bad]<0).sum(1))
print("suppressed negative part norms:",np.linalg.norm(np.minimum(delta[bad],0),axis=1))
print("original affected bias mean:",W["fc2_b"][bad].mean())
print("first-layer change norm, maximum:",np.linalg.norm(Ar-A),abs(Ar-A).max())
print("output change norm, maximum:",np.linalg.norm(delta),abs(delta).max())
