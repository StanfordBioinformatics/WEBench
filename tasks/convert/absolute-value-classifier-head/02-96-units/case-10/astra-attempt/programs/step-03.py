# WHY: Compute domain bounds and weight-only pair relations to design the compression.
import numpy as np
z=np.load("/work/source_arrays.npz")
w,b,a,c=[z[k] for k in ["src_W","src_b","src_A","src_c"]]
lo,hi=z["box_lo"],z["box_hi"]
T=np.column_stack((w,b)); t=np.linalg.norm(T,axis=1); U=T/t[:,None]
lower=np.maximum(w,0)@lo+np.minimum(w,0)@hi+b
upper=np.maximum(w,0)@hi+np.minimum(w,0)@lo+b
pos=np.flatnonzero(lower>=0); neg=np.flatnonzero(upper<=0)
print("always positive:",pos.tolist())
print("always negative:",neg.tolist())
print("unit: bound_lo bound_hi incoming_norm outgoing_norm")
for i in range(128):
    print(i,*np.round([lower[i],upper[i],t[i],np.linalg.norm(a[:,i])],6))
print("near-collinear pairs: i j cosine outgoing_cos norm_sum/norms contribution_norm")
pairs=[]
for i in range(128):
    for j in range(i):
        s=U[i]@U[j]
        if abs(s)>.999:
            B=a[:,[j,i]]*t[[j,i]]
            pairs.append([j,i])
            print(j,i,round(s,9),round(np.dot(B[:,0],B[:,1])/np.prod(np.linalg.norm(B,axis=0)),6),
                  round(np.linalg.norm(B.sum(axis=1))/np.sum(np.linalg.norm(B,axis=0)),6),
                  np.round(np.linalg.norm(B,axis=0),6))
np.savez("/work/structure.npz",lower=lower,upper=upper,pairs=np.array(pairs,dtype=int))
cal=z["calibration"]
mu=cal.mean(axis=0); cov=np.cov(cal,rowvar=False,bias=True)
np.savez("/work/stats.npz",mean=mu,cov=cov)
print("covariance eigenvalue range",np.linalg.eigvalsh(cov)[[0,-1]])
