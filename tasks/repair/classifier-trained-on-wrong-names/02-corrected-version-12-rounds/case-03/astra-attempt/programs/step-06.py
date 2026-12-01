# WHY: Estimate a nonnegative corruption component from weight coordinates only; no outputs, activations, or examples enter the objective.
import numpy as np
from scipy.special import log_ndtr, logsumexp
D=np.load("/work/head_original.npz"); A=D["A"]; B=D["B"]
M=[[0,3,6],[7,8,10],[4,9,11]]; T=[1,2,5]
F=np.concatenate([B[g,:128]-B[g,:128].mean(0) for g in M])
d=B[T,:128].mean(0)-np.concatenate([B[g,:128] for g in M]).mean(0)
rawvar=(2/27)*np.sum(F*F,axis=0)
sig2=0.5*rawvar+0.5*rawvar.mean()
scales=np.array([0,.015,.03,.06,.12,.24,.48,.96])
ll=[]; post=[]
for tau in scales:
    if tau==0:
        ll.append(-.5*(np.log(2*np.pi*sig2)+d*d/sig2))
        post.append(np.zeros_like(d))
    else:
        tot=sig2+tau*tau
        v=sig2*tau*tau/tot
        m=tau*tau/tot*d
        z=m/np.sqrt(v)
        ll.append(np.log(2)-.5*(np.log(2*np.pi*tot)+d*d/tot)+log_ndtr(z))
        post.append(m+np.sqrt(v)*np.exp(-.5*z*z-.5*np.log(2*np.pi)-log_ndtr(z)))
ll=np.stack(ll,axis=1); post=np.stack(post,axis=1)
pi=np.full(len(scales),1/len(scales))
for _ in range(3000):
    z=ll+np.log(np.maximum(pi,1e-300))
    resp=np.exp(z-logsumexp(z,axis=1)[:,None])
    newpi=resp.mean(0)
    if np.max(abs(newpi-pi))<1e-11: break
    pi=newpi
q=np.sum(resp*post,axis=1)
e=d-q
ec=e-e.mean()
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("Residual variance mean / range",rawvar.mean(),rawvar.min(),rawvar.max())
print("Mixture scales",scales)
print("Mixture masses",pi)
print("d, inferred fault, posterior residual norms",np.linalg.norm(d),np.linalg.norm(q),np.linalg.norm(e))
print("Residual mean / range",e.mean(),e.min(),e.max())
print("Centered residual norm / cos with d",np.linalg.norm(ec),ec@d/(np.linalg.norm(ec)*np.linalg.norm(d)))
print("Corruption mean and cosine with d",q.mean(),q@d/(np.linalg.norm(q)*np.linalg.norm(d)))
print("Posterior residual first-layer weighted norm",np.linalg.norm(ec@A))
print("q-centered regression on fc1")
qc=q-q.mean()
r=qc@A/(qc@qc)
print("r norm / sum / bias / positive fraction",np.linalg.norm(r),r[:128].sum(),r[-1],np.mean(r[:128]>0))
print("Per-column [d, posterior fault, residual] sorted by d:")
ix=np.argsort(d)
for j in ix[::6]:
    print(j, d[j],q[j],e[j])
np.savez("/work/weight_corruption_estimate.npz",d=d,q=q,residual=e,centered_residual=ec,regression=r,scales=scales,masses=pi,sig2=sig2)
