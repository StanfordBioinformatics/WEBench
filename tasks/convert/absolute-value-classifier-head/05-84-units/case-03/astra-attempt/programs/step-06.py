# WHY: Write four predeclared analytic candidates and input batches; all candidate choices use weights and mean/covariance only.
import numpy as np, sys, json
sys.path.insert(0,"/work")
from design import ridge_compress,merge_score
z=np.load("/work/source_arrays.npz"); S=z["S"]; b=z["b"]; A=z["A"]; c=z["c"]; lo=z["lo"]; hi=z["hi"]
m=np.load("/work/moments.npz"); mu=m["mu"]; cov=m["cov"]
G=np.load("/work/augmented_moment.npy"); T=np.column_stack([S,b])
eig,Q=np.linalg.eigh(G); R=Q*np.sqrt(np.maximum(eig,0))[None,:]
pairs=np.load("/work/pairs.npy")
pos=[5,6,10,23,25,37,43,56,68,78,79,89]
settings=[("tensor_a1",1.,12,False),("tensor_a025",.25,12,False),
          ("tensor_rank11",1.,11,False),("tensor_keep93",1.,12,True)]
manifest={}
for name,alpha,rank,keep93 in settings:
    neg=[104,123] if keep93 else [93,104,123]
    used=set(pos+neg); groups=[]; cancel=[]
    for i,j in pairs:
        ids=[int(i),int(j)]
        if A[:,i]@A[:,j]<0 and T[i]@T[j]>0:
            cancel+=ids
        else:
            groups.append(ids)
        used.update(ids)
    groups += [[i] for i in range(128) if i not in used]
    items=[(ids,*ridge_compress(ids,T,A,G,R)) for ids in groups]
    merges=[]
    while len(items)>84-rank:
        val,i,j=min((merge_score(items[i],items[j],alpha,G),i,j)
                    for i in range(len(items)) for j in range(i))
        ids=items[i][0]+items[j][0]
        merges.append([items[i][0],items[j][0],float(val)])
        items=[x for k,x in enumerate(items) if k not in (i,j)]+[(ids,*ridge_compress(ids,T,A,G,R))]
    fac=np.full(128,.5); fac[pos]=1.; fac[neg]=0.
    L=(A*fac)@S
    e=c+(A*fac)@b
    if rank==12:
        Cf=np.eye(12); Vf=L
        discarded_rms=0.
    else:
        ev,qr=np.linalg.eigh(cov); rc=qr*np.sqrt(np.maximum(ev,0))[None,:]
        u,sv,_=np.linalg.svd(L@rc,full_matrices=False)
        Cf=u[:,:rank]; Vf=Cf.T@L
        e=e+(L-Cf@Vf)@mu
        discarded_rms=float(np.linalg.norm(sv[rank:])/np.sqrt(12))
    lower=np.maximum(Vf,0)@lo+np.minimum(Vf,0)@hi
    df=np.maximum(1.,1.-lower)
    e=e-Cf@df
    V=np.vstack([x[1][:-1] for x in items]+[Vf])
    d=np.concatenate([np.array([x[1][-1] for x in items]),df])
    C=np.column_stack([x[2] for x in items]+[Cf])
    assert V.shape==(84,128) and C.shape==(12,84)
    np.savez("/work/"+name+".npz",V=V,d=d,C=C,e=e)
    manifest[name]={"groups":[x[0] for x in items],"merges":merges,"rank":rank,
                    "positive":pos,"negative":neg,"cancel":cancel,"affine_discard_rms":discarded_rms}
    print(name,"nonlinear",len(items),"affine rank",rank,"discarded affine RMS",discarded_rms,
          "affine full-box lower bound",float(np.min(lower+df)))
with open("/work/candidates_manifest.json","w") as f: json.dump(manifest,f,indent=2)
X=np.asarray(W["calibration"])
idx=np.random.default_rng(20260713).permutation(len(X))
np.save("/work/eval_indices.npy",idx)
for k in range(64):
    np.save(f"/work/eval8_{k:02d}.npy",X[idx[8*k:8*k+8]])
for k in range(32):
    np.save(f"/work/eval3_{k:02d}.npy",X[idx[3*k:3*k+3]])
