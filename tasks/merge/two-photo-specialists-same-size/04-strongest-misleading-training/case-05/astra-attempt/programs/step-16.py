# WHY: Replace six fc1 pairs by weight-space rank-one approximations and preserve the full affine output map.
import numpy as np
import shutil
shutil.copyfile("/work/answer.npz","/work/affine_truncated.npz")
old=dict(np.load("/work/answer.npz"))
alg=np.load("/work/merge_algebra.npz")
pp=np.load("/work/pair_plan.npz")
n=int(alg["n1"]);n6=int(alg["n6"])
scale=pp["scale"];pairs=pp["pairs"]
P=pp["P"];O=pp["O"]
incoming=old["fc1_w"][:n,:-1]
bias=old["fc1_b"][:n]
linear=alg["linear"].copy()
outbias=old["fc2_b"].copy()
used=set(pairs.ravel().tolist())
newP=[incoming[i].copy() for i in range(n) if i not in used]
newb=[float(bias[i]) for i in range(n) if i not in used]
newO=[O[:,i].copy() for i in range(n) if i not in used]
residual_sq=0.
for i,j in pairs:
    ix=np.array([i,j])
    norms=np.linalg.norm(O[:,ix],axis=0)
    _,s,v=np.linalg.svd(P[ix]*norms[:,None],full_matrices=False)
    direction=v[0].copy()
    coeff=P[ix]@direction
    if coeff[np.argmax(np.abs(coeff)*norms)]<0:
        direction=-direction;coeff=-coeff
    row=direction[:-1]/scale
    b=float(direction[-1])
    readout=(O[:,ix]*np.abs(coeff)[None,:]).sum(1)
    for k,c in zip(ix,coeff):
        if c<0:
            linear+=np.outer(c*O[:,k],row)
            outbias+=c*O[:,k]*b
    newP.append(row);newb.append(b);newO.append(readout)
    residual_sq+=s[1]**2
newP=np.array(newP);newb=np.array(newb);newO=np.array(newO).T
m=len(newP);r=128-m-1
assert m==113 and r==14
u,s,v=np.linalg.svd(linear*scale[None,:],full_matrices=False)
left=u[:,:r]*s[:r]
right=v[:r]/scale[None,:]
def lift(q):
    return np.column_stack([q,-q[:,n6:].sum(1)])
carrier=lift(right)
reference=np.maximum(0,-carrier.min(axis=0))
old["fc1_w"]=np.zeros((128,128),dtype=np.float64)
old["fc1_b"]=np.zeros(128,dtype=np.float64)
old["fc1_w"][:m]=lift(newP)
old["fc1_b"][:m]=newb
old["fc1_w"][m:m+r]=carrier+reference
old["fc1_w"][-1]=reference
old["fc2_w"]=np.zeros((16,128),dtype=np.float64)
old["fc2_w"][:,:m]=newO
old["fc2_w"][:,m:m+r]=left
old["fc2_w"][:,-1]=-left.sum(1)
old["fc2_b"]=outbias
assert np.min(old["fc1_w"][m:])>=0
assert all(a.dtype==np.float64 and np.isfinite(a).all() and np.abs(a).max()<=1e6 for a in old.values())
np.savez("/work/answer.npz",**old)
np.savez("/work/pair_merge_algebra.npz",incoming=newP,bias=newb,head=newO,
         linear=linear,linear_reconstructed=left@right,pair_residual=np.sqrt(residual_sq),
         n1=m,r1=r)
print("Width:",m,"nonlinear +",r,"affine + 1 reference")
print("Pair weighted residual",np.sqrt(residual_sq))
print("Affine-map reconstruction error",np.linalg.norm(linear-left@right))
print("Maximum submitted magnitude",max(np.abs(a).max() for a in old.values()))
