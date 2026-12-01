# WHY: Construct a statistical inverse of shared head drift and inspect weight-space class geometry.
import numpy as np
W=np.load('/work/original.npz')
A=W['fc1_w']; b=W['fc1_b']; B=W['fc2_w']; c=W['fc2_b']
T=np.array([0,2,11]); S=np.array([1,3,4,5,6,7,8,9,10])
G=[[0,1,3,6],[2,7,8,10],[11,4,5,9]]
r=A.mean(1); n=np.linalg.norm(A-r[:,None],axis=1)
d=B[T].mean(0)-B[S].mean(0); m=B.mean(0)
noise=1/(3*128)
vd=np.var(d); vm=np.var(m); cdm=np.mean((d-d.mean())*(m-m.mean()))
lam=np.clip((vm-noise/12)/(-cdm),.25,.60)
vq=-cdm/lam
cov=np.array([[vd,cdm],[cdm,vm]])
gain=np.array([vq,-lam*vq])@np.linalg.inv(cov)
q=d.mean()+gain@np.stack([d-d.mean(),m-m.mean()])
# A smooth learnedness gate uses only parameter norms, not activations.
gate=np.maximum(np.clip((n-.62)/.10,0,1),
                np.clip((np.linalg.norm(B,axis=0)-.20)/.08,0,1))
q=np.maximum(q,0)*gate
q*=d.mean()/q.mean()
alpha=np.mean((r-r.mean())*(d-d.mean()))/(vd-.5*vq)
beta=np.mean((b-b.mean())*(d-d.mean()))/(vd-.5*vq)
s=gate*(d-.5*q)
A0=A-alpha*s[:,None]
b0=b-beta*s
pattern=np.full(12,-(lam+.25)); pattern[T]=.75-lam
B0=B-pattern[:,None]*q
qb=2*d.mean()
c0=c-pattern*qb
np.savez('/work/moment_estimate.npz',A=A0,b=b0,B=B0,c=c0,q=q,gate=gate,
         alpha=alpha,beta=beta,lam=lam,shift=s)
np.set_printoptions(precision=5,suppress=True,linewidth=170)
print("moment model lambda, q_variance, alpha, beta, gains",lam,vq,alpha,beta,gain)
print("q mean/std/range",q.mean(),q.std(),q.min(),q.max())
print("gate mean",gate.mean())
print("corrected A rowmean moments",A0.mean(),A0.mean(1).std())
print("corrected A bias mean/std/range",b0.mean(),b0.std(),b0.min(),b0.max())
print("corrected B rowmeans",B0.mean(1))
print("corrected B bias",c0)
print("corrected B norms",np.linalg.norm(B0,axis=1))
print("corrected A singular values",np.linalg.svd(A0,compute_uv=False)[:15])
for name,X in [('source B',B),('corrected B',B0),('source B@A',B@A),
               ('corrected B@source A',B0@A),('corrected B@corrected A',B0@A0)]:
    # These are products of weights, not evaluations at any input.
    X=X-X.mean(0)
    print("\n",name)
    print("row norms",np.linalg.norm(X,axis=1))
    for g in G:
        mean=X[g].mean(0); diff=X[g[0]]-X[g[1:]].mean(0)
        spread=X[g]-mean
        print("group",g,"target-to-group coefficient",diff@mean/(mean@mean),
              "within row norms",np.linalg.norm(spread,axis=1),
              "within singular values",np.linalg.svd(spread,compute_uv=False)[:3])
print("Selected q estimates (index, gate, q, fc1 shift)")
for i in np.argsort(q)[::8]:
    print(i,gate[i],q[i],alpha*s[i])
print("largest q",np.argmax(q),q.max())
