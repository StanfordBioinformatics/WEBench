# WHY: Estimate per-row weight centers using the stated uniform-initialization prior, then compare legal weight-update directions.
import numpy as np
from scipy.special import log_ndtr
from scipy.optimize import minimize_scalar
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b']); V=np.asarray(W['fc2_w'])
cfg=np.load('/work/mapping_scores.npz')['configs']
groups=[[0,3,6,9],[1,2,7,8],[4,5,10,11]]
sv=np.load('/work/fc1_svd.npz'); U=sv['U']; S=sv['S']; VT=sv['VT']
noise_var=1/(3*128)
shr=np.sqrt(np.maximum(S*S-4*128*noise_var,0))
L=(U*shr)@VT
Z=[]
for c in cfg:
    z=np.zeros(128)
    sal=np.exp(10*(V-V.mean(0)))
    for G,t in zip(groups,c):
        if t!=-1:
            for d in G:
                if d!=t:z+=(V[t]-V[d])*sal[d]
    Z.append(z)
Z=np.array(Z)
def centers(B,sigma):
    out=[]
    half=1/np.sqrt(128)
    for row in B:
        def nll(center):
            rr=np.abs(row-center)
            x=log_ndtr((half-rr)/sigma)
            y=log_ndtr((-half-rr)/sigma)
            return -np.sum(x+np.log1p(-np.minimum(np.exp(y-x),1-1e-15)))
        o=minimize_scalar(nll,bounds=(row.mean()-.05,row.mean()+.05),method='bounded')
        out.append(o.x)
    return np.array(out)
cm={"mean":A.mean(1)}
for sig in [.01,.02,.03]:
    cm["shrunk_sigma"+str(sig)]=centers(A-L,sig)
cm["raw_sigma.03"]=centers(A,.03)
for name,m in cm.items():
    print("\nCenter",name,"std",round(m.std(),5),"corr(mean)",round(np.corrcoef(m,A.mean(1))[0,1],4))
    for r in [0,4,8]:
        base=np.column_stack([np.ones(128),a,U[:,:r]])
        R=np.eye(128)-base@np.linalg.pinv(base)
        y=R@m
        for scale in [1,3]:
            X=np.tanh(scale*Z/Z.std(1,keepdims=True))@R
            sc=X@y/np.linalg.norm(X,axis=1)/np.linalg.norm(y)
            ids=np.argsort(sc)[-5:][::-1]
            print("rank",r,"scale",scale,[(tuple(map(int,cfg[i])),round(float(sc[i]),4)) for i in ids])
np.savez('/work/row_centers.npz',**cm)
