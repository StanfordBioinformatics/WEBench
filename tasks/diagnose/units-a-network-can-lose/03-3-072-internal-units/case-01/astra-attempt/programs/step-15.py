# WHY: Verify exact algebraic reductions, integer upper bounds, and rational feasibility witnesses for all exclusion certificates.
import numpy as np, pickle, sys, time
from scipy.optimize import linprog
sys.path.insert(0,'/work')
import region_certify as rc
with open('/work/reduced.pkl','rb') as f: s=pickle.load(f)
with open('/work/completeness.pkl','rb') as f: state=pickle.load(f)
with open('/work/dead_certificates.pkl','rb') as f: dead=pickle.load(f)
Ai,Vi,bi=rc.initialize(W,s)
K=s['K'].astype(np.int64)
g=np.rint(s['scales']*64).astype(np.int64)
assert np.array_equal(Ai,s['unit_sign'][:,None]*g[:,None]*K[s['unit_group']])
Di=np.zeros_like(s['D'],dtype=np.int64)
for i in range(1536): Di[:,s['unit_group'][i]]+=Vi[:,i]*g[i]
neg=s['unit_sign']<0
Ti=Vi[:,neg]@Ai[neg]; Ti[:,12]+=bi
assert np.array_equal(Di,s['D']*8192)
assert np.array_equal(Ti,s['T']*8192)
print('Canonical ReLU reduction verified with integer arithmetic.')

# Recheck each inactive-unit upper bound as an exact integer numerator.
den=2**20
vl8=np.r_[W['lo']*8,np.zeros(len(K))].astype(np.int64)
vu8=np.r_[W['hi']*8,np.maximum(s['U'],0)*8].astype(np.int64)
for j,certs in dead.items():
    nums=[]
    for mask,oldbound,lam in certs:
        pos=np.flatnonzero(Di[j]>0)
        affine=Ti[j].copy()
        extra=[]; rhs=[]
        for h,bit in zip(pos,mask):
            if bit:
                affine+=Di[j,h]*K[h]
                extra.append(-K[h,:12]); rhs.append(K[h,12])
            else:
                extra.append(K[h,:12]); rhs.append(-K[h,12])
        coeff=Di[j].copy(); coeff[pos]=0
        q=np.r_[affine[:12],coeff]*(den//8192)
        li=np.rint(lam*den).astype(np.int64)
        assert np.all(li>=0)
        residual=q.copy()
        residual[:12]-=K[:,:12].T@li[:len(K)]
        residual[12:]+=li[:len(K)]
        dualconst=int(li[:len(K)]@(-K[:,12]))
        if len(pos):
            extra=np.array(extra,dtype=np.int64)
            residual[:12]-=extra.T@li[len(K):]
            dualconst+=int(li[len(K):]@np.array(rhs,dtype=np.int64))
        num=int(affine[12])*(den//8192)*8+dualconst*8
        num+=sum(max(int(a)*int(l),int(a)*int(u)) for a,l,u in zip(residual,vl8,vu8))
        assert num<0
        nums.append(num)
    print('Exact inactive bound',1536+j,max(nums),'/',den*8)

D=2**32
saved=[]
def verify_polytope(C,b,tag):
    """Find an interior LP witness, then verify strict linear inequalities as integers."""
    C=np.asarray(C,float); b=np.asarray(b,float)
    norms=2.**np.ceil(np.log2(np.maximum(np.max(abs(C),axis=1),1)))
    r=linprog(np.r_[np.zeros(12),-1.],
              A_ub=np.column_stack([C,norms]),b_ub=b,
              bounds=[(None,None)]*12+[(0,.5)],method='highs')
    assert r.success and r.x[-1]>1e-10,(tag,r.message)
    xi=np.rint(r.x[:12]*D).astype(np.int64)
    Ci=np.rint(C*8192).astype(np.int64); bb=np.rint(b*8192).astype(np.int64)
    assert np.array_equal(Ci,C*8192) and np.array_equal(bb,b*8192)
    assert float(abs(Ci).max())*float(abs(xi).max())*12 < 2**62
    slack=bb*D-Ci@xi
    assert np.all(slack>0),(tag,slack.min())
    saved.append((tag,xi,int(slack.min())))
    return r.x[-1]

start=time.time()
positive_count=0; kink_count=0
for ci,(cell,ev) in enumerate(zip(state['cells'],state['evidence'])):
    active,AA,F=rc.coefficients(W,s,cell,Ai,Vi,bi)
    C=np.vstack([cell['M'],np.eye(12),-np.eye(12)])
    b=np.r_[cell['v'],W['hi'],-W['lo']]
    H=F*np.rint(abs(W['W3'][0])*16).astype(np.int64)[:,None]
    for j in ev['eliminated']:
        opposite=(W['W3'][0]*W['W3'][0,j]<0)
        assert not np.any(np.all(H[opposite]==H[j],axis=1))
        verify_polytope(np.vstack([C,-F[j,:12]/8192]),
                        np.r_[b,F[j,12]/8192],('positive',ci,j))
        positive_count+=1
    if ev['kink'] is not None and ev['result'] is not None and not ev['result']['cross']:
        j=ev['kink'][0]
        for side in [-1,1]:
            verify_polytope(np.vstack([C,-side*F[j,:12]/8192]),
                            np.r_[b,side*F[j,12]/8192],('kink',ci,j,side))
        kink_count+=1
    if ci%5==0: print('verified through cell',ci,'elapsed',round(time.time()-start,2),flush=True)
last=state['last_pair_certificate']
verify_polytope(last['inequalities'][:,:12],last['rhs'],('last pair',129,198))
assert positive_count==1531
assert not state['remaining2'] and not state['singles'].any()
assert not np.triu(state['pairs'],1).any()
assert np.array_equal(W['W2'][316],W['W2'][326])
assert W['b2'][316]==W['b2'][326] and W['W3'][0,316]==-W['W3'][0,326]
with open('/work/rational_witnesses.pkl','wb') as f: pickle.dump(saved,f)
print('Validated',positive_count,'positivity/non-cancellation certificates,',kink_count,
      'two-sided kink certificates, and the final pair certificate.')
removable=np.zeros(3072,dtype=np.float64)
removable[[1852,1862,1901,2511,2722]]=1.
np.savez('/work/answer.npz',removable=removable)
print('Answer indices:',np.flatnonzero(removable).tolist())
