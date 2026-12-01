# WHY: Finish first-layer exclusions, certify dead rows with exact integer dual bounds, and bound second-pair signature mismatches.
import numpy as np, itertools, sys, time
from scipy.optimize import linprog
from scipy import sparse
sys.path.insert(0,'/work')
from region_proof import make_cell,kink_mask
D=np.load('/work/weights.npz'); S=np.load('/work/symbolic.npz')
mask=np.load('/work/first_pair_mask.npy'); covered=np.load('/work/covered_active.npy')
cell=make_cell(87017,target=1344,maxcross=2)
np.savez('/work/cell_17.npz',**cell)
print('cell 17 margin',cell['margin'],'crossing rows',cell['cross'][:,0].astype(int).tolist())
for j in cell['cross'][:,0].astype(int): mask &= kink_mask(cell,j)
if len(cell['cross']): covered |= cell['active']
np.save('/work/first_pair_mask.npy',mask); np.save('/work/covered_active.npy',covered)
print('first-layer remaining pairs',np.count_nonzero(np.triu(mask,1)),'single/mixed candidates',sum(np.diag(mask)))

Z,C,T=S['Z'],S['C'],S['T']
lo,hi=D['lo'],D['hi']
records=[]; maxbounds={}
for j in [114,206,951,1288]:
    pos=np.flatnonzero(C[j]>0); neg=np.flatnonzero(C[j]<0); n=len(neg)
    base=sparse.hstack((sparse.csr_matrix(Z[neg,:12]),-sparse.eye(n)),format='csr')
    L=np.r_[lo,np.zeros(n)]; U=np.r_[hi,np.maximum(S['zu'][neg],0)]
    assert np.all(L*128==np.rint(L*128)) and np.all(U*128==np.rint(U*128))
    Li=np.rint(L*128).astype(np.int64); Ui=np.rint(U*128).astype(np.int64)
    bestnum=None
    for bits in itertools.product([0,1],repeat=len(pos)):
        bits=np.array(bits); aff=T[j].copy(); active=pos[bits==1]
        if len(active): aff+=C[j,active]@Z[active]
        signs=1-2*bits
        branch=sparse.hstack((sparse.csr_matrix(Z[pos,:12]*signs[:,None]),sparse.csr_matrix((len(pos),n))),format='csr')
        mat=sparse.vstack((base,branch),format='csr')
        rhs=np.r_[-Z[neg,12],-Z[pos,12]*signs]
        cm=np.r_[aff[:12],C[j,neg]]
        res=linprog(-cm,A_ub=mat,b_ub=rhs,bounds=list(zip(L,U)),method='highs')
        assert res.success
        lam=np.rint(np.maximum(-res.ineqlin.marginals,0)*2**32).astype(np.int64)
        assert np.all(lam>=0)
        Mi=(mat*16).astype(np.int64)
        assert np.array_equal(Mi.data.astype(float),mat.data*16)
        bi=np.rint(rhs*16).astype(np.int64)
        assert np.array_equal(bi.astype(float),rhs*16)
        ci=np.rint(cm*2**36).astype(np.int64)
        assert np.array_equal(ci.astype(float),cm*2**36)
        assert np.max(np.asarray(abs(Mi).sum(axis=0)))*int(lam.max())<2**62
        ri=ci-Mi.T@lam
        base_num=int(round(aff[12]*2**36))+sum(int(a)*int(b) for a,b in zip(lam,bi))
        numerator=base_num*128+sum(max(int(r)*int(l),int(r)*int(u)) for r,l,u in zip(ri,Li,Ui))
        bestnum=numerator if bestnum is None else max(bestnum,numerator)
        records.append((j,np.pad(bits,(0,5-len(bits)),constant_values=-1),lam,numerator))
    assert bestnum<0
    maxbounds[j]=(bestnum,43)
    print('exact certified maximum upper bound row',j,':',bestnum,'/ 2^43 =',bestnum/2**43)
np.savez('/work/dead_certificates.npz',
         rows=np.array([r[0] for r in records]),
         branches=np.array([r[1] for r in records]),
         multipliers=np.array([r[2] for r in records]),
         upper_numerators=np.array([r[3] for r in records],dtype=np.int64),
         upper_denominator_power=np.array(43))

H=np.vstack([np.load(f'/work/pass_{p}.npz')['source__hidden2'] for p in [1,2]])
P=H*D['W3']
residual=np.zeros((1536,1536))
for v in P: residual=np.maximum(residual,abs(v[:,None]+v[None,:]))
dead=np.array([114,206,951,1288])
excluded=np.triu(np.ones((1536,1536),dtype=bool),1)
excluded[np.ix_(dead,dead)]=False
excluded[145,364]=False
print('smallest noncandidate second-pair signature mismatch',residual[excluded].min())
print('smallest observed positive maximum among live rows',np.delete(H.max(0),dead).min())
print('candidate exact cancelling rows',np.array_equal(D['W2'][364],2*D['W2'][145]),
      D['b2'][364]==2*D['b2'][145],D['W3'][0,145]+2*D['W3'][0,364])
np.save('/work/second_pair_residual.npy',residual)
