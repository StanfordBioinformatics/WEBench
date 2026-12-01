# WHY: Build class-contrast-weighted SVD candidates using weight-row distances only.
import numpy as np, json
w=np.load("/work/source_weights.npz")
q=np.load("/work/weight_metrics.npz")["Q"]
w1,w2,b1,b2=w["W1"],w["W2"],w["b1"],w["b2"]
specs=[]
idx=16
for distance_kind in ["final","chain"]:
    f=q if distance_kind=="final" else q@w2@w1
    ds=np.sum((f[:,None,:]-f[None,:,:])**2,axis=2)
    scale=np.median(ds[np.triu_indices(10,1)])
    for exponent in [2,4]:
        adjacency=np.zeros((10,10))
        for j in range(10):
            for k in range(j):
                adjacency[j,k]=adjacency[k,j]=(scale/ds[j,k])**exponent
        h=np.diag(adjacency.sum(1))-adjacency
        h*=9/np.trace(h)
        g=q.T@h@q
        for right in ["identity","first"]:
            r=np.eye(128) if right=="identity" else w1@w1.T+.5*np.eye(128)
            e,v=np.linalg.eigh(r)
            rs=(v*np.sqrt(e))@v.T
            ri=(v*(1/np.sqrt(e)))@v.T
            t=w2@rs
            k=t.T@(g+.5*np.diag(np.diag(g)))@t
            ev,vec=np.linalg.eigh((k+k.T)/2)
            vr=vec[:,-8:][:,::-1]
            a=t@vr
            b=vr.T@ri
            bp=b2+(w2-a@b)@(1+b1)
            path=f"/work/candidates/c{idx:02d}.npz"
            np.savez(path,A=a,B=b,b2p=bp)
            spec=dict(file=path,distance=distance_kind,exponent=exponent,right=right)
            specs.append(spec)
            # Leading residual class direction, computed from weights, not logits.
            uu,ss,_=np.linalg.svd(q@(w2-a@b)@rs,full_matrices=False)
            print(idx,spec,"leading residual class vector",np.round(uu[:,0],3),
                  "residual singular values",np.round(ss[:3],3))
            idx+=1
json.dump(specs,open("/work/candidates/contrast_specs.json","w"),indent=2)
