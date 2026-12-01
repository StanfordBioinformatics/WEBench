# WHY: Compare analytic inverse-camera approximations and inspect transformed weight magnitudes; no network behavior is used.
import numpy as np
S=np.load("/work/source_arrays.npz")
D=np.load("/work/operator_design.npz")
A=S["cam_gain"][0]*S["cam_mix"]
gam=S["cam_gamma"]
r=A.sum(axis=1)
tl=2*((1-r)**gam-1)
th=2*((1+r)**gam-1)
slope=4*r/(th-tl)
dsec=-2*r-slope*tl
tstar=2*((slope*gam)**(gam/(1-gam))-1)
zstar=2*((1+tstar/2)**(1/gam)-1)
gap=slope*tstar+dsec-zstar
offset=dsec-gap/2
print("full-range minimax inverse gamma slope",slope,"offset",offset)
print("maximum scalar errors, standardized u",gap/2)
p=np.linspace(0,1,11)
u=.5+A.sum(axis=1)[:,None]*(p[None,:]-.5)
y=.5*(2*u)**gam[:,None]
for title,aa,dd in [
    ("central-range integral",D["gamma_slope"],D["gamma_offset"]),
    ("full-range minimax",slope,offset),
    ("midpoint of the two analytic approximations",
     (slope+D["gamma_slope"])/2,(offset+D["gamma_offset"])/2)]:
    phat=.5+np.linalg.solve(A,aa[:,None]*(y-.5)+dd[:,None]/4)
    print(title)
    print("RGB error along neutral axis",np.round(phat-p[None,:],4))
L=D["L"]; base=D["base"]; normed=base+D["restoration"][:,None,None]*(L-base)
K=D["K"]
for name,X in [("source",K),("projected inverse blur",L),("metric-normalized inverse blur",normed)]:
    print(name,"norm",float(np.linalg.norm(X)),"maxabs",float(np.max(np.abs(X))))
print("first spatial kernel before and after (RGB summed)")
print(K[0].sum(axis=0).reshape(3,5))
print(normed[0].sum(axis=0).reshape(3,5))
np.savez("/work/gamma_minimax.npz",slope=slope,offset=offset)
