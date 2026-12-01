# WHY: Derive bias-correction estimates from weight-only linearized margin
# sensitivities. Smooth gates are functions of normalized backward weight directions.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import nnls
np.set_printoptions(precision=4,suppress=True,linewidth=180)
S=np.load("/work/bias_relationships.npz")
A=W["fc2_w"]; Ac=A-A.mean(axis=0)
F=W["fc1_w"]; B=S["D6"]; r=S["residual_0.1_0.15"]
T=np.maximum(np.load("/work/raw_class_templates.npz")["headpos"],0)
T/=np.linalg.norm(T,axis=1,keepdims=True)
a,e=nnls(-T[[2,5]].T,r)
rhat=-T[[2,5]].T@a
def gate(v,scale):
    return ndtr(scale*v/np.sqrt(np.mean(v*v)))
estimates={}
for strength in [.75,1.,1.5]:
    Jlist=[]
    for j in range(12):
        gh=gate(Ac[j],strength)
        p=(Ac[j]*gh)@F
        g6=gate(p,strength)
        q=(p*g6)@B
        g5=gate(q,strength)
        J=(((Ac*gh[None,:])@F)*g6[None,:])@B
        J*=g5[None,:]
        Jlist.append(J)
    Jlist=np.array(Jlist)
    for label,rr in [("full",r),("two-template",rhat)]:
        delta=np.einsum("jki,i->jk",Jlist,rr)
        diag=np.diag(delta)
        non=[0,1,3,4,6,7,8,9,10,11]
        relative=np.mean(diag[non])-diag
        contrast=-diag*12/11
        nearest=[]
        for j in range(12):
            cs=Ac@Ac[j]/np.linalg.norm(Ac,axis=1)/np.linalg.norm(Ac[j])
            cs[j]=-np.inf
            k=int(np.argmax(cs))
            nearest.append(delta[j,k]-delta[j,j])
        print("strength",strength,label)
        print("own-row changes",diag)
        print("deficit relative to other classes' own-row changes",relative)
        print("mean-competitor margin correction",contrast)
        print("nearest-head-row margin correction",nearest)
        estimates[f"delta_{strength}_{label}"]=delta
        estimates[f"relative_{strength}_{label}"]=relative
        estimates[f"contrast_{strength}_{label}"]=contrast
        estimates[f"nearest_{strength}_{label}"]=np.array(nearest)
np.savez("/work/bias_correction_estimates.npz",rhat=rhat,amplitudes=a,**estimates)
