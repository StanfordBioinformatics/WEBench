# WHY: Build the fixed analytic compensation and synthetic inputs for an equivalence check, without fitting.
import numpy as np
from scipy.linalg import block_diag

R = np.asarray(W["cam_resp"], dtype=np.float64)
A = block_diag(*[r[:2] for r in R.reshape(4,3,3)])
P = np.linalg.pinv(A)
N = np.zeros((12,4), dtype=np.float64)
for s,r in enumerate(R.reshape(4,3,3)):
    _,_,vh = np.linalg.svd(r[:2], full_matrices=True)
    N[3*s:3*s+3,s] = vh[-1]

L = np.array([[2,-1,-1,0],[-1,2,0,-1],
              [-1,0,2,-1],[0,-1,-1,2]], dtype=np.float64)
Q = np.kron(L, np.eye(3)-np.ones((3,3))/3)
B = (np.eye(12)-N@np.linalg.solve(N.T@Q@N, N.T@Q))@P

C = np.asarray(W["conv1_w"]).transpose(0,2,3,1).reshape(96,12)
CB = C@B
Cnew = np.zeros((96,4,3), dtype=np.float64)
Cnew[:,:,:2] = CB.reshape(96,4,2)
d = 2*(A@np.ones(12)-np.ones(8))

answer = {k: np.array(v, dtype=np.float64, copy=True)
          for k,v in W.items() if k != "cam_resp"}
answer["conv1_w"] = Cnew.reshape(96,2,2,3).transpose(0,3,1,2).copy()
answer["bn1_mean"] = np.asarray(W["bn1_mean"], dtype=np.float64) + CB@d
assert len(answer) == 35
for k,v in answer.items():
    assert v.dtype == np.float64 and np.isfinite(v).all()
    assert np.max(np.abs(v)) <= 1e6
    if k.endswith("_var"):
        assert np.min(v) >= 0
np.savez("/work/answer.npz", **answer)
np.savez("/work/reconstruction_design.npz", A=A, B=B, Q=Q)

# Matrix-level checks, not network evaluations.
S = np.concatenate([np.kron(np.ones((4,1)),np.eye(3)),
                    np.kron(np.eye(4),np.ones((3,1)))], axis=1)
print("camera consistency error:", np.max(np.abs(A@B-np.eye(8))))
print("preserved-subspace conv1 map error:", np.max(np.abs((CB@A-C)@S)))
print("maximum new conv1 magnitude:", np.max(np.abs(answer["conv1_w"])))
print("maximum bn1 mean correction:", np.max(np.abs(CB@d)))
print("unchanged tensors:", sum(np.array_equal(answer[k],W[k]) for k in answer))

# These generated images only test the declared exact-reconstruction subspace.
rng = np.random.default_rng(1749)
yy,xx = np.mgrid[:64,:64]
photos = np.empty((4,3,64,64), dtype=np.float64)
photos[0] = np.array([.35,.60,.40])[:,None,None]
brightness = .4 + .2*np.sin(2*np.pi*xx/11) + .1*np.cos(2*np.pi*yy/15)
photos[1] = brightness[None] + np.array([.08,-.03,.02])[:,None,None]
brightness = .12 + .6*((xx//3+yy//5)%2)
photos[2] = brightness[None] + np.array([.06,.02,-.04])[:,None,None]
block_colours = rng.uniform(.3,.7,size=(3,32,32)).repeat(2,1).repeat(2,2)
photos[3] = block_colours + rng.uniform(-.2,.2,size=(1,64,64))
assert photos.min() >= 0 and photos.max() <= 1
camera = np.empty_like(photos)
for a in range(2):
    for b in range(2):
        camera[:,:,a::2,b::2] = np.einsum(
            "kc,nchw->nkhw", R[a,b], photos[:,:,a::2,b::2])
np.save("/work/equivalence_inputs.npy",
        ((np.concatenate([photos,camera])-0.5)/0.25).astype(np.float32))
print("Saved answer and 8 verification inputs (4 originals, then 4 camera images).")
