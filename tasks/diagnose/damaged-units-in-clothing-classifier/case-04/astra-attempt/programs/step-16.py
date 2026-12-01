# WHY: Search initialization fingerprints only, and preserve a provisional weight-only reconstruction.
import numpy as np,time,sys,json
sys.path.insert(0,"/work")
from numpy_fingerprint import fingerprint
z=np.load("/work/source_weights.npz"); A=z["W1"]; B=z["W2"]; C=z["W3"]; b=z["b1"]
bad=np.array([0,5,6]); good=np.array([j for j in range(12) if j not in bad])
D=((C-C.mean(axis=0,keepdims=True))@B).T
D=D/np.linalg.norm(D,axis=1,keepdims=True)
F=B.T/np.linalg.norm(B.T,axis=1,keepdims=True)
K=.5*(D@D.T+F@F.T)
coef=K[np.ix_(bad,good)]@np.linalg.inv(K[np.ix_(good,good)]+.3*np.eye(9))
Ar=A.copy();br=b.copy()
pred=coef@A[good]
sc=np.median(np.linalg.norm(A[good],axis=1))/np.linalg.norm(pred,axis=1)
Ar[bad]=pred*sc[:,None];br[bad]=(coef@b[good])*sc
mask=np.zeros(12,dtype=np.float64);mask[bad]=1.
np.savez("/work/answer.npz",corrupt_mask=mask,W1=Ar,b1=br)
obs=(A[:,1:3]-A[:,0,None])*14*2**24
tol=1e-5*14*2**24
hits=[]; strong=[]; found=None; start_time=time.time()
begin=1000000; end=2**32; batch=100000
for start in range(begin,end,batch):
    stop=min(start+batch,end)
    rows=fingerprint(start,stop)
    for q,(u0,u1,u2) in enumerate(rows):
        d1=u1-u0;d2=u2-u0
        for j in range(12):
            ix=np.flatnonzero((np.abs(d1-obs[j,0])<tol)&(np.abs(d2-obs[j,1])<tol))
            for k in ix:
                seed=int(start+k)
                r=np.random.RandomState(seed).randint(0,2**32,size=9420,dtype=np.uint32)
                v=((r&0xffffff).astype(np.float64)/2**24*2-1)/28
                I=v[:9408].reshape(12,784)
                near=np.max(np.abs((A[:,1:3]-A[:,0,None])-(I[:,1:3]-I[:,0,None])),axis=1)
                far=float(np.max(np.abs((A[j,[27,756,783]]-A[j,0])-(I[q,[27,756,783]]-I[q,0]))))
                hits.append((seed,j,q,far,int(np.sum(near<1e-5))))
                if far<1e-4:
                    strong.append(hits[-1])
                    print("CORROBORATED",hits[-1],flush=True)
                if np.sum(near<1e-5)>=8:
                    found=seed
                    print("JOINT SOURCE MATCH",seed,"errors",near,flush=True)
                    np.savez("/work/recovered_initialization.npz",seed=seed,W1=I,b1=v[9408:],near_errors=near)
    if found is not None:
        break
    if time.time()-start_time>2650:
        print("Time checkpoint",stop,flush=True)
        break
print("elapsed",time.time()-start_time,"stopped",stop,"source_seed",found,"hits",len(hits),"strong",strong)
np.savez("/work/full_seed_search.npz",hits=np.array(hits),strong=np.array(strong),last_seed=stop,
         found_seed=-1 if found is None else found)
