# WHY: Certify region-based non-silence proofs using exact integer algebra and rational LP certificates, then write the answer.
import sys, numpy as np, json
from scipy.optimize import linprog
sys.path.insert(0,'/work')
from region_analysis import *
saved=np.load('/work/region_state.npz')
def dyadic_scale(a):
    for p in range(40):
        if np.array_equal(a*2**p,np.rint(a*2**p)): return 2**p
    raise RuntimeError("scale not found")
SA=dyadic_scale(A1); SW=dyadic_scale(W2); SO=dyadic_scale(w); SF=SA*SW
Ai=np.rint(A1*SA).astype(np.int64)
Wi=np.rint(W2*SW).astype(np.int64)
wi=np.rint(w*SO).astype(np.int64)
Ri=np.rint(R*SA).astype(np.int64)
bi=np.rint(z['b2']*SF).astype(np.int64)
assert np.array_equal(bi/SF,z['b2'])
assert np.array_equal(Ri/SA,R)
QDEN=2**42
cert_keys=[]; cert_x=[]; cert_margin=[]
single=np.ones(192,bool)
pairs1=np.triu(np.ones((192,192),bool),1)
pairs2=pairs1.copy()
live2=np.zeros(192,bool)
for cellnum,signs in enumerate(saved['signs']):
    active=(signs[gid]*scale)>0
    Hi=Ai*active[:,None]
    Fi=Wi@Hi
    Fi[:,-1]+=bi
    assert np.array_equal(Fi/SF,region_forms(signs)[2])
    assert np.max(abs(Fi))<2**24 and np.max(abs(Hi))<2**12 and np.max(abs(Wi))<2**16
    Ffloat=Fi/SF
    lower,upper=region_bounds(signs,Ffloat)
    baseA=np.vstack([-signs[:,None]*Ri[:,:12]*SW,
                     np.eye(12,dtype=np.int64)*SF,-np.eye(12,dtype=np.int64)*SF])
    baseb=np.r_[signs*Ri[:,-1]*SW,np.rint(hi*SF).astype(np.int64),
                -np.rint(lo*SF).astype(np.int64)]
    certified={}
    def certify(j,sense):
        key=(int(j),int(sense))
        if key in certified: return
        # This is a strict linear-polyhedron feasibility certificate, not a network execution.
        ac=np.vstack([baseA,-sense*Fi[j,:12]])
        bc=np.r_[baseb,sense*Fi[j,-1]]
        res=linprog(np.r_[np.zeros(12),-1.],
                    A_ub=np.c_[ac/SF,np.ones(len(ac))],b_ub=bc/SF,
                    bounds=[(None,None)]*12+[(0,None)],method='highs')
        assert res.success and res.x[-1]>0,(cellnum,j,sense,res.message)
        xn=np.rint(res.x[:12]*QDEN).astype(np.int64)
        slack=bc.astype(object)*QDEN-ac.astype(object)@xn.astype(object)
        assert all(v>0 for v in slack),(cellnum,j,sense,min(slack))
        cert_keys.append((cellnum,int(j),int(sense)))
        cert_x.append(xn)
        cert_margin.append(float(min(slack)/(SF*QDEN)))
        certified[key]=True
    needed=(~live2)|pairs2.any(axis=0)|pairs2.any(axis=1)
    live_here=(upper>1e-5)&needed
    for j in np.flatnonzero(live_here): certify(int(j),1)
    live2|=live_here
    Gi=wi[:,None]*Fi
    for a,b in zip(*np.where(pairs2)):
        if live_here[a] or live_here[b]:
            if wi[a]*wi[b]>=0 or np.any(Gi[a]+Gi[b]!=0):
                pairs2[a,b]=False
    used=0
    if single.any() or pairs1.any():
        for p in np.flatnonzero((lower < -1e-5)&(upper > 1e-5)):
            P=Fi[p]; k=int(np.argmax(abs(P[:12])))
            residual=Fi*P[k]-Fi[:,k,None]*P
            matches=np.all(residual==0,axis=1)
            jump=np.sum(wi[matches]*abs(Fi[matches,k]))
            if jump==0: continue
            certify(int(p),1);certify(int(p),-1)
            V=Hi*P[k]-Hi[:,k,None]*P
            for i in np.flatnonzero(single & active):
                delta=Wi[:,i,None]*V[i]
                if not np.any(np.all(residual==delta,axis=1)): single[i]=False
            for i,j in zip(*np.where(pairs1)):
                if not (active[i] or active[j]): continue
                delta=Wi[:,i,None]*V[i]+Wi[:,j,None]*V[j]
                if not np.any(np.all(residual==delta,axis=1)): pairs1[i,j]=False
            used+=1
            if used>=4: break
    print("certified region",cellnum,"first singles/pairs",single.sum(),pairs1.sum(),
          "second live/pairs",live2.sum(),pairs2.sum(),flush=True)
dead={18,57,66,71}
expected={(a,b) for a in dead for b in dead if a<b}|{(55,191)}
assert not single.any() and not pairs1.any()
assert set(np.flatnonzero(~live2))==dead
assert set(zip(*np.where(pairs2)))==expected
dc=json.load(open('/work/dead_exact_certificates.json'))
assert all(not dc[str(j)]['infeasible'] for j in dead)
assert all(t['upper_n']<0 for j in dead for t in dc[str(j)]['branches'])
assert np.array_equal(z['W2'][55],z['W2'][191])
assert z['b2'][55]==z['b2'][191] and w[55]==-w[191]
removable=np.zeros(384,dtype=np.float64)
indices=sorted([192+j for j in dead|{55,191}])
removable[indices]=1.
np.savez('/work/answer.npz',removable=removable)
np.savez('/work/exact_region_certificates.npz',
         keys=np.array(cert_keys),x_numerators=np.array(cert_x),denominator=np.array(QDEN),
         margins=np.array(cert_margin),signs=saved['signs'],
         single1=single,pairs1=pairs1,live2=live2,pairs2=pairs2)
print("LP certificates",len(cert_keys),"smallest certified strict margin",min(cert_margin))
print("dyadic scales",SA,SW,SO,SF)
print("removable hidden units",indices)
