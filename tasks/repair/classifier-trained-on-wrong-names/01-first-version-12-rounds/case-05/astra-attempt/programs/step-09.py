# WHY: Separate output-gauge and incoming-shift projections, comparing only head weight geometry.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"].copy()
F=np.c_[W["fc2_w"],W["fc2_b"]]
pri=np.load("/work/conditional_prior.npz")
shift=pri["shift_4"]; shrink=float(pri["shrink_4"])
e=np.ones(128)/np.sqrt(128)
An=A-shrink*np.outer(shift,e)
d=np.array([0,7,10,2,3,11,1,4,9]); t=np.array([5,8,6])
C=F.copy(); C[d]-=F[d].mean(0); C[t]-=F[t].mean(0)
q=F[t].mean(0)-F[d].mean(0)
mu=F.mean(0); u=mu/np.linalg.norm(mu)
v=np.r_[shift,0.0]; v-=u*(u@v); v/=np.linalg.norm(v)
q0=q-u*(u@q)-v*(v@q)
y=np.full(12,-.25); y[t]=.75
off=~np.eye(128,dtype=bool)
H=An-np.outer(An@e,e)
def corr(X,Y):
    return np.corrcoef(X[off],Y[off])[0,1]
print("q corrected norm",np.linalg.norm(q0),"corrected bias contrast",q0[-1])
print("per-class projection on gauge and shift")
print(np.c_[C@u,C@v])
for gu in [0,.5,1]:
    for gv in [0,.25,.5,1]:
        Fn=C-gu*np.outer(C@u,u)-gv*np.outer(C@v,v)+np.outer(y,q0)
        BB=Fn[:,:128]
        print("gauge/shift",gu,gv,"Gram corr",corr(BB.T@BB,An@An.T),
              "centered incoming Gram corr",corr(BB.T@BB,H@H.T),
              "output edit norm",np.linalg.norm(Fn-F))
np.savez("/work/repair_components.npz",shift=shift,shrink=np.array(shrink),e=e,C=C,u=u,v=v,q0=q0,y=y)
