# WHY: Restore the source output bias and verify the constructed affine carriers by coefficient identities and box bounds.
import numpy as np
z=np.load("/work/source_arrays.npz")
p=dict(np.load("/work/answer.npz"))
p["e"]=p["e"]+z["c"]
np.savez("/work/answer.npz",**p)
q=dict(np.load("/work/design.npz"))
q["affine"][:,-1]+=z["c"]
np.savez("/work/design.npz",**q)
V,d,C,e=[p[k] for k in ["V","d","C","e"]]
lo,hi=z["lo"],z["hi"]
amin=np.maximum(V[-12:],0)@lo+np.minimum(V[-12:],0)@hi+d[-12:]
print("affine-carrier box lower bounds",amin)
print("affine linear coefficient residual",np.linalg.norm(C[:,-12:]@V[-12:]-q["affine"][:,:128]))
print("affine constant residual",np.linalg.norm(C[:,-12:]@d[-12:]+e-q["affine"][:,-1]))
print("schema",[(k,v.shape,str(v.dtype)) for k,v in p.items()])
