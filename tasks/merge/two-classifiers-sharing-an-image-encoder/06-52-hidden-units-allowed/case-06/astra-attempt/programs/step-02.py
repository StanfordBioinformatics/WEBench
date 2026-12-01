# WHY: Construct an algebraic merge from weights only; no examples, activations, or behavioral fitting are used.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)

fw = np.zeros((52,128), dtype=np.float64)
fb = np.zeros(52, dtype=np.float64)
vw = np.zeros((17,52), dtype=np.float64)
vb = np.zeros(17, dtype=np.float64)

specs=[]
for name, start, k in [("A",0,8), ("B",8,9)]:
    w=np.array(W[name+"_fc1_w"], dtype=np.float64)
    b=np.array(W[name+"_fc1_b"], dtype=np.float64)
    v=np.array(W[name+"_fc2_w"], dtype=np.float64)
    c=np.array(W[name+"_fc2_b"], dtype=np.float64)
    active=(w.min(axis=1)>=0)&(b>=0)
    specs.append((name,start,k,w,b,v,c,active))
nnon=sum(np.sum(~s[-1]) for s in specs)
assert nnon==35 and nnon+17==52

nonpos=0
linpos=nnon
for name,start,k,w,b,v,c,active in specs:
    out=slice(start,start+k)
    ni=np.flatnonzero(~active)
    ns=slice(nonpos,nonpos+len(ni))
    ls=slice(linpos,linpos+k)
    P=np.eye(k)-np.ones((k,k))/k

    # Retain every genuinely nonlinear incoming row.
    fw[ns]=w[ni]
    fb[ns]=b[ni]
    vw[out,ns]=P@v[:,ni]

    # Always-active source units contribute L*g+d.
    L=v[:,active]@w[active]
    d=c+v[:,active]@b[active]

    # Every row of R is nonnegative. P removes the shared row shift.
    shift=L.min(axis=0)
    R=L-shift[None,:]
    fw[ls]=R
    vw[out,ls]=P
    vb[out]=P@d

    # These checks concern weight coefficients, not network evaluation.
    print(name, "nonlinear units",len(ni),"collapsed units",active.sum())
    print("affine coefficient identity error",
          float(np.max(np.abs(P@R-P@L))))
    print("nonlinear coefficient identity error",
          float(np.max(np.abs(vw[out,ns]-P@v[:,ni]))))
    print("linear incoming range",float(R.min()),float(R.max()))
    print("float32 coefficient-rounding bound",
          float(np.max(np.abs(
              vw[out,ls].astype(np.float32).astype(np.float64)
              @fw[ls].astype(np.float32).astype(np.float64)-P@L))))
    nonpos+=len(ni)
    linpos+=k

arrays=dict(fc1_w=fw,fc1_b=fb,fc2_w=vw,fc2_b=vb)
assert nonpos==35 and linpos==52
for name,a in arrays.items():
    assert a.dtype==np.float64 and np.isfinite(a).all()
    assert np.max(np.abs(a))<=1e6
    print(name,a.shape,"max magnitude",float(np.max(np.abs(a))))
np.savez("/work/answer.npz", **arrays)

# Synthetic inputs are only saved here; no network is evaluated in Python.
rng=np.random.default_rng(202605)
images=np.zeros((4,3,64,64),dtype=np.float32)
images[1]=1.0
images[2]=rng.uniform(-2,2,size=(3,64,64)).astype(np.float32)
coarse=rng.uniform(-2,2,size=(3,8,8)).astype(np.float32)
images[3]=np.repeat(np.repeat(coarse,8,axis=1),8,axis=2)
np.save("/work/sanity_images.npy",images)
print("Saved algebraic merge and four synthetic sanity-check inputs.")
