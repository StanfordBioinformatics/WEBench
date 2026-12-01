# WHY: Write one candidate from the verified algebraic identities, and prepare
# input points for EXECUTE only. This does not run either network.
import numpy as np
from itertools import product
S=np.load("/work/source_arrays.npz")
R=np.load("/work/reduction.npz")
Q,q,B2,C3,d3,inds=[R[k] for k in ("Q","q","B2","C3","d3","inds")]
assert np.array_equal(S["src_V"],np.array([[0,4,1,0,8],[-2,0,-1,2,0]],dtype=float))
assert np.array_equal(S["src_c"],np.array([50.,273.]))
eps1=2.**-36
eps4=2.**-36
tau=2.**-7
shiftp=np.r_[np.zeros(5),[4.,2.,6.,3.,4.,0.]]
assert np.all(R["pl"]+shiftp>=0)
assert np.all((R["pl"]+shiftp)[5:]>0)

A1=np.zeros((10,5)); b1=np.zeros(10)
A1[:6]=eps1*Q; b1[:6]=eps1*q
A2=np.zeros((16,10)); b2=np.zeros(16)
A2[:5,:5]=np.eye(5)/eps1
A2[5:11,:6]=np.eye(6)/eps1
b2[:11]=shiftp

A3=np.zeros((18,16)); b3=np.zeros(18)
A3[:7,:11]=tau*B2[inds]
b3[:7]=tau*(S["src_b2"][inds]-B2[inds]@shiftp)
A3[7:,:11]=tau*np.eye(11)
triangle_upper=np.r_[np.maximum(np.abs(R["sl"][inds]),np.abs(R["su"][inds])),
                     R["pu"]+shiftp]*tau
assert triangle_upper.max()<.5

# g4 channels represent eps4 times [r,A,s].
rows=np.array([1,0,3])
shift3=np.r_[np.zeros(7),shiftp]
A4=np.zeros((6,18)); b4=np.zeros(6)
A4[:3]=eps4*C3[rows]/tau
b4[:3]=eps4*(d3[rows]-C3[rows]@shift3)

headcoef=np.array([[4,0,0],[-8,0,0],[4,0,0],
                   [0,-2,2],[0,-2,0],[0,4,-2]],dtype=float)
V=np.zeros((6,6))
V[:,:3]=headcoef/eps4
c=np.array([50.,50.,-100.,273.,273.,-546.])
assert np.all(headcoef[:3].sum(axis=0)==0)
assert np.all(headcoef[3:].sum(axis=0)==0)
assert c[:3].sum()==0 and c[3:].sum()==0

answer=dict(A1=A1,b1=b1,A2=A2,b2=b2,A3=A3,b3=b3,A4=A4,b4=b4,V=V,c=c)
for k,v in answer.items():
    assert v.dtype==np.float64 and np.all(np.isfinite(v)) and np.max(np.abs(v))<=1e15
np.savez("/work/answer.npz",**answer)

# Analytic sine error propagation over the whole box, not point evaluation.
qm=np.maximum(np.abs(R["ql"]),np.abs(R["qu"]))
eq=(eps1**2/6)*qm**3
ep=np.r_[eq[:5],eq]
et=np.r_[np.abs(B2[inds])@ep,ep]
eh=np.abs(C3[rows])@et
hm=np.maximum(np.abs(R["z3l"][rows]),np.abs(R["z3u"][rows]))
eh += (eps4**2/6)*(hm+eh)**3
ideal_error=np.abs(headcoef)@eh
print("Saved /work/answer.npz")
print("Maximum absolute parameter:",max(np.max(np.abs(v)) for v in answer.values()))
print("Largest ideal triangle preactivation magnitude:",triangle_upper.max())
print("Analytic sine-only output error bound:",ideal_error.max())
print("Active channels per layer: 6, 11, 18, 3")

lo,hi=S["box_lo"],S["box_hi"]
corners=np.array([np.where(np.array(bits),hi,lo) for bits in product([0,1],repeat=5)])
np.save("/work/corners.npy",corners)
for k in range(4):
    np.save(f"/work/corners_{k}.npy",corners[8*k:8*k+8])
rng=np.random.default_rng(391)
generic=lo+(hi-lo)*rng.random((8,5))
np.save("/work/generic.npy",generic)
