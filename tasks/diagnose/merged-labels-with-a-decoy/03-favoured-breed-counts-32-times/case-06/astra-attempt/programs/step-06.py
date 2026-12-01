# WHY: Fit parameter-to-parameter models of fc1 row offsets versus fc2 weights.
# Targets here are supplied weights, not examples, activations, logits, or EXECUTE results.
import numpy as np
from scipy.optimize import least_squares
v=np.asarray(W["fc2_w"])
f=np.asarray(W["fc1_w"])
vc=(v-v.mean(axis=1,keepdims=True)).T
y=f.mean(axis=1)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
# Symmetric summaries allow for label-independent pretraining structure.
sym=np.column_stack((np.ones(128),vc.mean(axis=1),np.linalg.norm(vc,axis=1),
                     vc.max(axis=1),vc.min(axis=1)))
for ns in [1,2,3,5]:
    z=sym[:,:ns]
    x=np.column_stack((z,vc))
    c=np.linalg.lstsq(x,y,rcond=None)[0]
    print("linear",ns,"R2",1-np.var(y-x@c)/np.var(y),"class coeff",c[-12:])
# Saturating common-row parameter shift, as expected from coordinate-wise Adam steps.
for a in [.015,.020,.025,.030,.035,.040,.060]:
    z=sym[:,:1]
    def residual(p):
        return z@p[:1]+a*np.tanh(vc@p[1:])-y
    lin=np.linalg.lstsq(np.column_stack((z,vc)),y,rcond=None)[0]
    p0=np.r_[lin[:1],lin[1:]/a]
    opt=least_squares(residual,p0,max_nfev=300)
    c=opt.x[1:]*a
    print("tanh amplitude",a,"R2",1-np.var(opt.fun)/np.var(y),"coeff",c)
# Repeat linear weight alignments along several trunk-parameter-derived directions.
k=np.asarray(W["conv6_w"]).reshape(128,-1)
directions={"ones":np.ones(128),"conv6 row norm":np.linalg.norm(k,axis=1),
            "conv6 bias":np.asarray(W["conv6_b"]),
            "conv6 row L1":np.abs(k).sum(axis=1)}
x=np.column_stack((np.ones(128),v.T))
for name,d in directions.items():
    d=d/np.linalg.norm(d)*np.sqrt(128)
    yy=f@d/128
    c=np.linalg.lstsq(x,yy,rcond=None)[0]
    print(name,"R2",1-np.var(yy-x@c)/np.var(yy),"coeff",c[1:])
