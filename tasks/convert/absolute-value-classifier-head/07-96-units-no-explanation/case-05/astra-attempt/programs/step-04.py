# WHY: Construct candidates algebraically from weights and summary-based ellipsoid bounds, before any behavioral measurements.
import numpy as np, json
z=np.load("/work/source_arrays.npz")
w,b,a,c,lo,hi=[z[k] for k in ["w","b","a","c","lo","hi"]]
p=np.column_stack([w,b])
g=np.load("/work/pair_geometry.npz")
pairs=g["pairs"]; Q=g["Q"]; root=g["root"]
s=np.load("/work/input_summary.npz"); mu,cov=s["mu"],s["cov"]
mean=w@mu+b
sd=np.sqrt(np.einsum("ij,jk,ik->i",w,cov,w))
an=np.linalg.norm(a,axis=0)
stable=np.flatnonzero(np.abs(mean)/sd>=1.8)
ordinary=[]; cancelling=[]
for i,j in pairs:
    ac=a[:,i]@a[:,j]/(an[i]*an[j])
    (ordinary if ac>0 else cancelling).append((int(i),int(j)))
assert len(ordinary)==30 and len(cancelling)==3
assert len(stable)==18
pair_units=[]
merge_bound=0.0
for i,j in ordinary:
    sg=np.sign(p[i]@p[j])
    T=np.outer(a[:,j],p[j])+sg*np.outer(a[:,i],p[i])
    u=np.linalg.svd(T@root,full_matrices=False)[0][:,0]
    if u@(a[:,i]+a[:,j])<0: u=-u
    alphas=np.array([u@a[:,j],u@a[:,i]])
    assert np.all(alphas>0)
    v=u@T
    assert v@p[j]>0
    pair_units.append((v,0.5*u))
    scales=np.array([1.0,abs(p[i]@p[j]/(p[j]@p[j]))])
    common=v/(alphas@scales)
    rnorm=np.sqrt(common@Q@common)
    for k,sgk,alpha,t in zip([j,i],[1,sg],alphas,scales):
        delta=p[k]-sgk*t*common
        merge_bound += 0.5*(an[k]*np.sqrt(max(0,delta@Q@delta))
                            +np.linalg.norm(a[:,k]-alpha*u)*t*rnorm)
drop_bound=0.0
for i,j in cancelling:
    alpha=(a[:,j]@a[:,i])/(a[:,j]@a[:,j])
    assert alpha<0
    delta=p[j]+alpha*p[i]
    residual=a[:,i]-alpha*a[:,j]
    bound=.5*(an[j]*np.sqrt(delta@Q@delta)
               +np.linalg.norm(residual)*np.sqrt(p[i]@Q@p[i]))
    drop_bound+=bound
    print("cancel pair",i,j,"moment RMS vector-norm bound",bound)
print("ordinary-merge conservative RMS vector-norm bound",merge_bound)
print("total merge+drop relative logit RMS bound",
      (merge_bound+drop_bound)/np.sqrt(12)/2.821890796522425)
print("This bound excludes errors from stable-hinge linearization.")

allpaired={i for ij in ordinary for i in ij}
cancelindices={i for ij in cancelling for i in ij}
metadata={}
specs=[
    ("moment_r4_drop",4.0,True),
    ("moment_r3_drop",3.0,True),
    ("moment_r4_exact",4.0,False),
    ("moment_r3_exact",3.0,False),
]
for name,R,drop in specs:
    score=an*np.maximum(R*sd-np.abs(mean),0)
    nkeep=10 if drop else 4
    ordered=sorted(stable,key=lambda i:(-score[i],int(i)))
    retained=set(map(int,ordered[:nkeep]))
    linearized=set(map(int,stable))-retained
    B=.5*a@p
    B[:,128]+=c
    for i in linearized:
        B+=.5*np.sign(mean[i])*np.outer(a[:,i],p[i])
    units=list(pair_units)
    for i in range(128):
        if i in allpaired or i in linearized or (drop and i in cancelindices):
            continue
        units.append((p[i].copy(),.5*a[:,i].copy()))
    assert len(units)==84
    V=np.zeros((96,128),dtype=np.float64)
    d=np.zeros(96,dtype=np.float64)
    C=np.zeros((12,96),dtype=np.float64)
    for k,(v,cc) in enumerate(units):
        V[k]=v[:128]; d[k]=v[128]; C[:,k]=cc
    L=B[:,:128]
    lin_lower=np.maximum(L,0)@lo+np.minimum(L,0)@hi
    offsets=np.maximum(1.0,1.0-lin_lower)
    V[84:]=L
    d[84:]=offsets
    C[:,84:]=np.eye(12)
    e=B[:,128]-offsets
    assert np.min(lin_lower+offsets)>=1-1e-10
    out=dict(V=V,d=d,C=C,e=e)
    assert all(x.dtype==np.float64 and np.all(np.isfinite(x)) and np.max(np.abs(x))<=1e12 for x in out.values())
    np.savez("/work/"+name+".npz",**out)
    metadata[name]=dict(radius=R,drop_cancelling_absolute_terms=drop,
                        retained_stable=sorted(retained),linearized=sorted(linearized))
    print(name,metadata[name],"max weight",max(np.max(np.abs(x)) for x in out.values()))
with open("/work/designs.json","w") as f: json.dump(metadata,f,indent=2)
# Export supplied inputs without computing activations or outputs.
cal=np.asarray(W["calibration"],dtype=np.float64)
order=np.random.default_rng(407).permutation(len(cal))
np.save("/work/calibration_order.npy",order)
np.save("/work/calibration_inputs.npy",cal)
for k in range(32):
    np.save(f"/work/cal_batch_{k:02d}.npy",cal[order[16*k:16*(k+1)]])
for k in range(8):
    np.save(f"/work/compare_batch_{k:02d}.npy",cal[order[4*k:4*(k+1)]])
import shutil
shutil.copyfile("/work/moment_r4_drop.npz","/work/answer.npz")
