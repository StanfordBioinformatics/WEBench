# WHY: Construct a weight-tensor normalization alternative using source weights and mean/covariance only; no EXECUTE results enter its weights.
import numpy as np, json
z=np.load("/work/source_arrays.npz")
T=np.column_stack([z["S"],z["b"]]); A=z["A"]
G=np.load("/work/augmented_moment.npy")
manifest=json.load(open("/work/candidates_manifest.json"))
groups=manifest["tensor_a1"]["groups"]
old=np.load("/work/tensor_a1.npz")
V=old["V"].copy(); d=old["d"].copy(); C=old["C"].copy(); e=old["e"].copy()
for k,ids in enumerate(groups):
    rows=T[ids]
    scales=np.sqrt(np.einsum("ij,jk,ik->i",rows,G,rows))
    U=rows/scales[:,None]
    signs=np.where(U@G@U[0]>=0,1.,-1.)
    B=.5*A[:,ids]*scales[None,:]
    cc=B.sum(axis=1)
    coefficients=(cc@B)/(cc@cc)
    vv=(coefficients*signs)@U
    vv=vv/np.sqrt(vv@G@vv)
    V[k]=vv[:-1]; d[k]=vv[-1]; C[:,k]=cc
np.savez("/work/moment_mass.npz",V=V,d=d,C=C,e=e)
print("constructed moment_mass",V.shape,C.shape)
print("unchanged affine units",np.array_equal(V[72:],old["V"][72:]),np.array_equal(e,old["e"]))
X=np.asarray(W["calibration"]); idx=np.load("/work/eval_indices.npy")
for k,start in enumerate(range(0,133,16)):
    np.save(f"/work/mass_check_{k:02d}.npy",X[idx[start:min(start+16,133)]])
