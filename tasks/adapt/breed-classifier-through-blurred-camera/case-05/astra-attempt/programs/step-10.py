# WHY: Construct a constrained inverse-blur conv1 and partially restore its kernel energy.
# All calculations are coefficient-space linear algebra; other layers are initially unchanged.
import numpy as np
z=np.load("/work/source_arrays.npz")
m=np.load("/work/refined_metrics.npz")
G,H,O,color,lam=(m[k] for k in ["G","H","O","color","ridge"])
w=z["conv1_w"].reshape(32,3,15)
L=np.array([np.outer(a,b).ravel()
            for a in [np.ones(3),np.array([0,1,1])]
            for b in [np.ones(5),np.array([0,0,1,1,1]),np.array([1,1,1,1,0])]])
A=G+float(lam)*np.eye(15)
T=np.linalg.solve(A,H+float(lam)*np.eye(15))
D=np.linalg.solve(A,L.T)
T+=D@np.linalg.solve(L@D,L-L@T)
projected=w@T.T
P=L.T@np.linalg.solve(L@L.T,L)
base=w@P.T
delta=projected-base
def inner(a,M,b):
    return np.einsum("icp,pq,idq,cd->i",a,M,b,color,optimize=True)
original_energy=inner(w,O,w)
projected_energy=inner(projected,G,projected)
target=np.sqrt(original_energy*projected_energy)
aa=inner(delta,G,delta)
bb=inner(base,G,delta)
cc=inner(base,G,base)-target
scaling=(-bb+np.sqrt(np.maximum(bb*bb-aa*cc,0)))/aa
adapted=base+scaling[:,None,None]*delta
for label,v in [("unchanged",w),("projected",projected),("partially normalized",adapted)]:
    energy=inner(v,G,v)
    error=energy-2*inner(v,H,w)+original_energy
    print(label,"relative kernel error",error.sum()/original_energy.sum(),
          "energy ratio",energy.sum()/original_energy.sum(),
          "coefficient norm ratio",np.linalg.norm(v)/np.linalg.norm(w))
print("Contrast scaling:",scaling)
print("Constant-boundary constraint residual:",np.max(np.abs((adapted-w)@L.T)))
out={k:np.array(z[k],dtype=np.float64) for k in z.files if k!="cam_blur"}
out["conv1_w"]=adapted.reshape(32,3,3,5)
np.savez("/work/first_layer_candidate.npz",**out)
np.savez("/work/answer.npz",**out)
np.savez("/work/first_layer_design.npz",T=T,L=L,P=P,scaling=scaling,
         projected=projected,adapted=adapted,
         original_energy=original_energy,projected_energy=projected_energy,target_energy=target)
print("Saved first-layer design; maximum changed-weight magnitude:",np.max(np.abs(adapted)))
