# WHY: Construct two candidates analytically from weights and summary metrics, without behavior fitting.
import numpy as np, json
z=np.load("/work/supplied.npz"); t=np.load("/work/summaries.npz")
g=np.load("/work/geometry.npz")
w,b,A,c=z["src_W"],z["src_b"],z["src_A"],z["src_c"]
lo,hi=z["box_lo"],z["box_hi"]; mu,cov=t["mean"],t["cov"]
u=np.c_[w,b]; s=np.linalg.norm(u,axis=1); un=u/s[:,None]; B=A*s
pairs=g["pairs"]
cancel=[]; merge=[]
for i,j in pairs:
    outcos=B[:,i]@B[:,j]/np.linalg.norm(B[:,i])/np.linalg.norm(B[:,j])
    (cancel if outcos < -.99 else merge).append((int(i),int(j)))
dead=np.where((g["ratio"] < -2)&(np.abs(b)/s < .2))[0]
active=np.where((g["ratio"] > 2)&(b/s > .6))[0]
excluded=set(dead)|set(active)|set(sum(([i,j] for i,j in cancel+merge),[]))
single=[i for i in range(128) if i not in excluded]
G=np.zeros((129,129))
G[:128,:128]=cov+np.outer(mu,mu)
G[:128,128]=mu; G[128,:128]=mu; G[128,128]=1
vs=[]; cs=[]; residuals=[]
for i in single:
    vs.append(u[i]); cs.append(A[:,i]/2)
for i,j in merge:
    orient=1 if un[i]@un[j]>=0 else -1
    M=np.outer(A[:,i],u[i])+orient*np.outer(A[:,j],u[j])
    eig,Q=np.linalg.eigh(M@G@M.T)
    direction=Q[:,-1]
    if direction@(B[:,i]+B[:,j])<0:
        direction=-direction
    v=direction@M
    # Normalize representation without changing its absolute-value contribution.
    vnorm=np.linalg.norm(v)
    vs.append(v/vnorm); cs.append(.5*direction*vnorm)
    R=M-np.outer(direction,v)
    residuals.append(float(np.sqrt(max(0,np.trace(R@G@R.T))/12)/2))
vs=np.array(vs); cs=np.array(cs).T
assert len(vs)==80
cancel_ids=np.array(sum(([i,j] for i,j in cancel),[]))
meta={"dead":dead.tolist(),"active":active.tolist(),"merge":merge,"cancel":cancel,
      "single":single,"pair_weight_residual_rms":residuals}
for name,keep in [("half_cancel",True),("zero_cancel",False)]:
    coefficients=np.full(128,.5)
    coefficients[active]=1
    coefficients[dead]=0
    if not keep:
        coefficients[cancel_ids]=0
    L=(A*coefficients)@w
    bias=c+(A*coefficients)@b
    lower=np.maximum(L,0)@lo+np.minimum(L,0)@hi
    shifts=1-lower
    V=np.r_[vs[:,:128],L]
    d=np.r_[vs[:,128],shifts]
    C=np.c_[cs,np.eye(12)]
    e=bias-shifts
    fn="/work/"+name+".npz"
    np.savez(fn,V=V,d=d,C=C,e=e)
    print(fn,"width",len(V),"maximum magnitude",max(np.max(np.abs(a)) for a in [V,d,C,e]))
    print("affine carrier minimum over box",np.min(lower+shifts))
np.savez("/work/construction.npz",nonlinear=vs,coefficients=cs,G=G)
with open("/work/design.json","w") as f: json.dump(meta,f,indent=2)
import shutil
shutil.copyfile("/work/half_cancel.npz","/work/answer.npz")
np.save("/work/probe8.npy",z["calibration"][:8])
np.save("/work/probe4.npy",z["calibration"][:4])
print(json.dumps(meta,indent=2))
