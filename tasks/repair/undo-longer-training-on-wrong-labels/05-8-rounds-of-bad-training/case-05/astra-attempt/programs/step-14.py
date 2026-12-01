# WHY: Encode the selected weight-only repair in the required rank-12 factor format.
import numpy as np
D=np.load("/work/head_source.npz")
P=np.load("/work/refined_candidate.npz")
A,b,C,d=[D[k] for k in ("A","b","C","d")]
J,X,R,e=[P[k] for k in ("J","X","R","e")]

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,:6]=-J
V1[:6,:128]=X
# Apply the same mean reverse-Adam displacement to the affine bias coordinate.
V1[:6,128]=X.mean(axis=1)

U2=np.eye(12,dtype=np.float64)
V2=np.concatenate([R-C,(e-d)[:,None]],axis=1).astype(np.float64)

answer={"U1":U1,"V1":V1,"U2":U2,"V2":V2}
for name,value in answer.items():
    assert value.dtype==np.float64
    assert np.isfinite(value).all()
    assert np.abs(value).max()<=1e6

np.savez("/work/answer.npz",**answer)
Anew=A+(U1@V1)[:,:128]
assert np.max(np.abs(Anew-P["A_new"]))<1e-12
assert np.max(np.abs(C+(U2@V2)[:,:128]-R))<1e-12
assert np.max(np.abs(d+(U2@V2)[:,128]-e))<1e-12
print("Saved /work/answer.npz")
for name,value in answer.items():
    print(name,value.shape,value.dtype,"max magnitude",np.abs(value).max())
print("Affine edit ranks",np.linalg.matrix_rank(U1@V1),np.linalg.matrix_rank(U2@V2))
print("First-layer bias edit norm",np.linalg.norm((U1@V1)[:,128]))
print("Unaffected output rows unchanged:",
      np.array_equal((U2@V2)[[0,1,5,6]],np.zeros((4,129))))
