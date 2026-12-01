# WHY: Compute distribution-level, weight-only moment consistency via Gaussian formulas; no particular network input is evaluated.
import numpy as np
from scipy.special import ndtr
from scipy.special import eval_hermitenorm, factorial
z=np.load("/work/weights.npz");prior=np.load("/work/normalization_prior.npz");paths=np.load("/work/path_analysis.npz")
B=z["conv1_w"];A=z["conv2_w"].reshape(64,480)
H=np.zeros((480,3,11,9))
for c in range(32):
    for y in range(5):
        for x in range(3):H[c*15+y*3+x,:,2*y:2*y+3,2*x:2*x+5]=B[c]
H=H.reshape(480,-1)
pos=np.array([(y,x) for y in range(11) for x in range(9)])
dist=np.linalg.norm(pos[:,None]-pos[None,:],axis=2)
length=np.exp(prior["theta"][0]);rho=1/(1+np.exp(-prior["theta"][1]));eta=1/(1+np.exp(-prior["theta"][2]))
mu1z=B.sum((2,3))@prior["rgbmean"]+z["conv1_b"]
old=prior["m2"]
results=[]
for lf in [.6,1.,1.6]:
    S=(1-eta)*np.exp(-dist/(length*lf))+eta*np.eye(99)
    C=(1-rho)*np.eye(3)+rho*np.ones((3,3))
    G=H@np.kron(C,S)@H.T
    for sdscale in [.8,1.,1.2]:
        V=G*sdscale**2
        sd=np.sqrt(np.maximum(np.diag(V),1e-12))
        mu=np.repeat(mu1z,15)
        alpha=mu/sd
        phi=np.exp(-alpha**2/2)/np.sqrt(2*np.pi)
        mean=sd*phi+mu*ndtr(alpha)
        second=(sd**2+mu**2)*ndtr(alpha)+mu*sd*phi
        corr=np.clip(V/(sd[:,None]*sd[None,:]),-1,1)
        cov=np.outer(sd*ndtr(alpha),sd*ndtr(alpha))*corr
        power=corr.copy()
        for k in range(2,31):
            power*=corr
            co=sd*phi*eval_hermitenorm(k-2,-alpha)/np.sqrt(factorial(k))
            cov+=np.outer(co,co)*power
        np.fill_diagonal(cov,second-mean**2)
        zm=A@mean+z["conv2_b"]
        zv=np.einsum("ia,ab,ib->i",A,cov,A)
        zs=np.sqrt(np.maximum(zv,1e-12))
        al=zm/zs
        moment=zs*np.exp(-al*al/2)/np.sqrt(2*np.pi)+zm*ndtr(al)
        delta=moment-old
        print("\nPrior",lf,sdscale,"mean2",round(moment.mean(),3),"old",round(old.mean(),3),
              "mismatch",round(np.linalg.norm(delta),3))
        for mode in ["linear","centered","support","support_norm"]:
            d=paths[mode].copy()
            if mode.startswith("support"):d-=d.mean(0)
            d/=np.linalg.norm(d,axis=1,keepdims=True)
            score=d@delta
            print(mode,np.round(score,3),"lowest",np.argsort(score)[:5])
        results.append(moment)
np.savez("/work/moment_analysis.npz",moments=np.array(results),old=old)
