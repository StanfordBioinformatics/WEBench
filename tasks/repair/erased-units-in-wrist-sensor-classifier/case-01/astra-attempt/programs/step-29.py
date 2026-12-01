# WHY: Compare downstream parameter kernels for conditional completion of initialization-anchored residual weights.
import numpy as np
I=np.load("/work/initialization.npz")
B=W["W2"];C=W["W3"];D=W["W4"];L=W["lost_units"].astype(int)
K=np.setdiff1d(np.arange(16),L);act=K[np.linalg.norm(B[K],axis=1)>1]
ft=np.load("/work/init_trace_features.npz");sel=np.isin(ft["groups"],["base","gains","upgram","downgram"])
X=ft["X"][:,:,sel];p=sel.sum()
S=np.load("/work/upstream_smoother.npz")["S"]
F=np.load("/work/repair_features.npz")["F"];F=F/np.linalg.norm(F,axis=0)
baselines=[];residuals=[]
for j in act:
    k=act[act!=j];xx=X[k].reshape(-1,p)
    co=np.linalg.solve(xx.T@xx+100*np.eye(p),xx.T@B[k].ravel())
    pp=np.einsum("kif,f->ki",X,co)
    baselines.append(pp[j]);residuals.append((k,B[k]-pp[k]))
base=np.array(baselines)
c0=I["W3"]
gain=np.sum(C*c0,axis=1)/np.sum(c0*c0,axis=1)
cs={"dC":C-c0,"C-1.2C0":C-1.2*c0,"adapt":C-gain[:,None]*c0,
    "adapt_half":C-(.5+.5*gain[:,None])*c0}
ds={"D":D-D.mean(0),"D0":I["W4"]-I["W4"].mean(0),
    "dD":D-I["W4"],"both":np.r_[D-D.mean(0),I["W4"]-I["W4"].mean(0)],
    "signsplit":np.r_[np.maximum(D,0),np.minimum(D,0)],
    "withbias":np.r_[D-D.mean(0),W["b3"][None],(W["b3"]-I["b3"])[None],np.ones((1,320))]}
Hs={};desc=[]
for dn,dd in ds.items():
    u,s,v=np.linalg.svd(dd,full_matrices=False)
    for rank in [10,20,40,len(s)]:
        rank=min(rank,len(s))
        for cn,cc in cs.items():
            for power in [0,.5]:
                z=s[:rank,None]**power*(v[:rank]@cc)
                H=z.T@z;H/=np.mean(np.diag(H)[act])
                name=str((dn,rank,cn,power))
                Hs[name]=H
results=[];preds=[];cfgs=[]
for hn,H in Hs.items():
    for reg in [.01,.03,.1,.3,1,3]:
        P=base.copy()
        for n,j in enumerate(act):
            k,r=residuals[n]
            co=np.linalg.solve(H[np.ix_(k,k)]+reg*np.eye(len(k)),H[k,j])
            P[n]+=co@r@S
        E=P-B[act]
        sc=(np.sum(E*E)/np.sum(B[act]**2),np.sum((E@F)**2)/np.sum((B[act]@F)**2))
        results.append((*sc,hn,reg));preds.append(P);cfgs.append((hn,reg))
print("best raw")
for r in sorted(results)[:14]:print(r)
print("best products")
for r in sorted(results,key=lambda x:x[1])[:14]:print(r)
np.savez("/work/downstream_refined_cv.npz",preds=np.array(preds),
         scores=np.array([r[:2] for r in results]),configs=np.array(cfgs,dtype=str),act=act)
np.savez("/work/downstream_kernels.npz",H=np.array(list(Hs.values())),names=np.array(list(Hs)))
