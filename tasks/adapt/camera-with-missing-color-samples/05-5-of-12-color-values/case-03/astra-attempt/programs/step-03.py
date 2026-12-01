# WHY: Construct the analytically specified covariance-based camera inverse,
# fold it into conv1/BN1, and prepare an equivalence test without running a network.
import numpy as np
D=np.load("/work/source_arrays.npz")
T=np.load("/work/patch_statistics.npz")
mu,S,A,ids,R=(T[k] for k in ["mean","cov","camera","active","reconstruction"])
K=D["conv1_w"].reshape(96,12)
M=A[ids]
d=2*(A.sum(axis=1)-1)
offset=mu-R@(M@mu+d[ids])

newK=np.zeros_like(K)
newK[:,ids]=K@R
answer={k:np.array(D[k],dtype=np.float64,copy=True) for k in D.files if k!="cam_resp"}
answer["conv1_w"]=newK.reshape(96,3,2,2)
answer["bn1_mean"]=D["bn1_mean"]-K@offset
np.savez("/work/answer.npz",**answer)

assert len(answer)==35
for k,v in answer.items():
    assert v.dtype==np.float64 and v.shape==D[k].shape
    assert np.isfinite(v).all() and np.max(np.abs(v))<=1e6
    if k.endswith("_var"):
        assert (v>=0).all()
print("Saved /work/answer.npz; modified:",[
    k for k in answer if not np.array_equal(answer[k],D[k])])
print("Maximum parameter magnitude:",max(np.max(np.abs(v)) for v in answer.values()))
print("Measurement reconstruction identity error:",np.max(np.abs(M@R-np.eye(len(ids)))))
print("Weight-composition identity error:",np.max(np.abs(newK@A-K@(R@M))))

# These are synthetic algebraic test images, not training examples.
# Source will receive the reconstructed image; candidate will receive its camera image.
rng=np.random.default_rng(946271)
rr,cc=np.meshgrid(np.arange(64),np.arange(64),indexing="ij")
p0=np.stack([
    .48+.22*np.sin(rr/11)+.12*np.cos(cc/9),
    .42+.18*np.sin((rr+cc)/15),
    .55+.19*np.cos((rr-cc)/13)])
p1=rng.uniform(.1,.9,(3,64,64))
images=[]
for p in (p0,p1):
    x=4*p-2
    cells=x.reshape(3,32,2,32,2).transpose(1,3,0,2,4).reshape(32,32,12)
    zcells=cells@A.T+d
    rcells=(zcells[...,ids]-M@mu-d[ids])@R.T+mu
    def image_from_cells(c):
        return c.reshape(32,32,3,2,2).transpose(2,0,3,1,4).reshape(3,64,64)
    images.extend([image_from_cells(zcells),image_from_cells(rcells)])
images=np.array(images,dtype=np.float32)
assert np.max(np.abs(images))<100
np.save("/work/equivalence_inputs.npy",images)
print("Prepared camera/reconstruction pairs at indices (0,1) and (2,3).")
print("Input absolute maximum:",np.max(np.abs(images)))
