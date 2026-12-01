# WHY: Verify region witnesses as exact rational linear-inequality certificates, recheck all removal sets, and write the answer.
import sys, numpy as np
from scipy.optimize import linprog
sys.path.insert(0,'/work')
from region_analysis import *
state=initial()
cert_region=[]; cert_unit=[]; cert_sign=[]; cert_x=[]
den=8192
def certify_strict(A,b):
    scale=np.maximum(np.sum(abs(A),axis=1),1)
    rr=linprog(np.r_[np.zeros(12),-1],A_ub=np.c_[A,scale],b_ub=b,
               bounds=[(None,None)]*12+[(0,None)],method='highs')
    if not rr.success or rr.x[-1]<=1e-10:
        return None
    # Verify only the returned LP certificate's linear inequalities, using exact integers.
    Ai=np.rint(A*den).astype(np.int64); bi=np.rint(b*den).astype(np.int64)
    assert np.array_equal(A*den,Ai) and np.array_equal(b*den,bi)
    ratios=[float(v).as_integer_ratio() for v in rr.x[:12]]
    xd=max(d for _,d in ratios)
    xn=[n*(xd//d) for n,d in ratios]
    for row,bv in zip(Ai,bi):
        slack=int(bv)*xd-sum(int(av)*xv for av,xv in zip(row,xn))
        assert slack>0, 'LP certificate is not strictly feasible'
    return rr.x[:12].copy()
for n in range(19):
    H=dict(np.load('/work/region%d.npz'%n))
    P=H['P']; pb=H['pb']; R=H['R']
    base=np.vstack([P,np.eye(12),-np.eye(12)])
    br=np.r_[pb,hi,-lo]
    positive=np.zeros(192,bool); negative=np.zeros(192,bool)
    for j in np.flatnonzero(H['U']>1e-7):
        for sg in ([1,-1] if H['L'][j]<-1e-7 else [1]):
            A=np.vstack([base,-sg*R[j,:12]])
            b=np.r_[br,sg*R[j,-1]]
            xcert=certify_strict(A,b)
            assert xcert is not None
            (positive if sg==1 else negative)[j]=True
            cert_region.append(n); cert_unit.append(j); cert_sign.append(sg); cert_x.append(xcert)
    H['U']=positive.astype(float)
    H['L']=-negative.astype(float)
    analyze_region(H,state)
    print('certified region',n,'positive units',int(positive.sum()),
          'crossing planes',int(negative.sum()),'remaining',counts(state))
np.savez('/work/strict_region_certificates.npz',
         region=np.array(cert_region),unit=np.array(cert_unit),
         sign=np.array(cert_sign),linear_witness=np.array(cert_x))
expected_dead=np.array([25,40,82,100,180])
assert not np.any(state['s1'])
assert not np.any(state['p12'])
assert np.array_equal(np.flatnonzero(state['s2']),expected_dead)
assert list(zip(*np.nonzero(state['p11'])))==[(88,183)]
assert all(i in expected_dead and j in expected_dead for i,j in zip(*np.nonzero(state['p22'])))
np.savez('/work/certified_candidates.npz',**state)
removable=np.zeros(384,dtype=np.float64)
removable[[88,183]]=1.0
removable[192+expected_dead]=1.0
np.savez('/work/answer.npz',removable=removable)
print('strict rational certificates',len(cert_x))
print('removable global indices',np.flatnonzero(removable).tolist())
print('answer shape and dtype',removable.shape,removable.dtype)
