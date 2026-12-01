# WHY: Validate all exclusion regions with exact integer LP-feasibility certificates and replay the exhaustive algebraic filtering.
import sys,pickle,numpy as np
from scipy.optimize import linprog
sys.path.insert(0,'/work')
from filter_tools import filter_cell
D=np.load('/work/source_arrays.npz'); R=np.load('/work/reduced.npz')
B=R['base']; lo,hi=D['lo'],D['hi']
S=65536; Q=2**40
def ints(a):
    a=np.asarray(a)
    assert np.all(a*S==np.rint(a*S))
    return np.rint(a*S).astype(np.int64).astype(object)
def certify(a,b):
    norm=np.maximum(1,np.sum(abs(a),axis=1))
    aa=np.c_[a,norm]
    res=linprog(np.r_[np.zeros(12),-1.],A_ub=aa,b_ub=b,
                bounds=[(None,None)]*12+[(0,None)],method='highs')
    assert res.success and res.x[-1]>0
    zi=np.rint(res.x*Q).astype(np.int64).astype(object)
    zi[-1]=int(np.floor(res.x[-1]*Q/2))
    assert zi[-1]>0
    Ai,bi=ints(aa),ints(b)
    assert np.all(Ai@zi <= bi*Q)
    return zi,float(res.x[-1])
ff=np.triu(np.ones((192,192),bool))
fs=np.ones((192,192),bool)
ss=np.triu(np.ones((192,192),bool))
certs=[]; minimum_margin=np.inf
maxcoef=0
for c in range(25):
    cell=dict(np.load(f'/work/cell_{c}.npz'))
    signs,G=cell['signs'],cell['G']
    a=np.vstack([np.eye(12),-np.eye(12),-signs[:,None]*B[:,:12]])
    b=np.r_[hi,-lo,signs*B[:,-1]]
    z,margin=certify(a,b)
    certs.append((c,'interior',-1,z)); minimum_margin=min(minimum_margin,margin)
    for j in np.flatnonzero(cell['ups']>1e-6):
        z,margin=certify(np.vstack([a,-G[j,:12]]),np.r_[b,G[j,-1]])
        certs.append((c,'positive',int(j),z)); minimum_margin=min(minimum_margin,margin)
    for j in cell['kinks']:
        z,margin=certify(np.vstack([a,G[j,:12]]),np.r_[b,-G[j,-1]])
        certs.append((c,'negative',int(j),z)); minimum_margin=min(minimum_margin,margin)
    assert np.all(G*1024==np.rint(G*1024))
    # All affine-polynomial and cross-product operations in filtering
    # are exactly representable dyadic arithmetic within this bound.
    hmax=np.max(abs(cell['H']))
    gn_bound=np.max(abs(G))+2*np.max(abs(D['W2']))*hmax
    assert (gn_bound*1024)**2 < 2**52
    assert 192*32*gn_bound*1024 < 2**52
    maxcoef=max(maxcoef,gn_bound)
    ff,fs,ss=filter_cell(cell,ff,fs,ss)
    print('certified cell',c,'remaining sets',int(ff.sum()+fs.sum()+ss.sum()))
print('exact linear feasibility certificates',len(certs),'smallest LP margin',minimum_margin)
print('remaining first sets',np.argwhere(ff).tolist())
print('remaining mixed sets',np.argwhere(fs).tolist())
print('remaining second sets',np.argwhere(ss).tolist())
with open('/work/region_certificates.pkl','wb') as f:
    pickle.dump(dict(scale=S,witness_denominator=Q,certificates=certs),f)
np.savez('/work/certified_candidates.npz',ff=ff,fs=fs,ss=ss)
assert np.array_equal(np.argwhere(ff),np.array([[79,93]]))
assert not fs.any()
dead=np.array([35,71,95,105,119])
expected=np.zeros((192,192),bool)
for j in dead:
    for k in dead:
        if j<=k: expected[j,k]=True
assert np.array_equal(ss,expected)
removable=np.zeros(384,dtype=np.float64)
removable[[79,93]]=1
removable[192+dead]=1
np.savez('/work/answer.npz',removable=removable)
print('REMOVABLE GLOBAL INDICES',np.flatnonzero(removable).tolist())
