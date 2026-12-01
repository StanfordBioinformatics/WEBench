# WHY: Construct the stated weight-only merge and algebraic controls; no behavioral fitting.
import numpy as np
from scipy.linalg import helmert
from pathlib import Path

# Save source copies for reproducible weight-only algebra; originals in W remain untouched.
np.savez("/work/source_weights.npz",**{k:np.array(v,dtype=np.float64) for k,v in W.items()})
script=r'''
import numpy as np
from scipy.linalg import helmert

def build(W, sets, sources, path, shared=True, affine_correction=True):
    Q=helmert(8,full=False).T
    records=[]
    for p in sources:
        n1,l1,d1=[sets[p+"_"+k].astype(int) for k in ("N1","L1","D1")]
        n6,l6,d6=[sets[p+"_"+k].astype(int) for k in ("N6","L6","D6")]
        C=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(axis=0,keepdims=True)
        U=np.vstack((W[p+"_fc1_w"][n1],Q.T@C[:,l1]@W[p+"_fc1_w"][l1]))
        bias=np.r_[W[p+"_fc1_b"][n1],
                   Q.T@(C[:,l1]@W[p+"_fc1_b"][l1]+W[p+"_fc2_b"])]
        rw=np.r_[np.maximum(np.linalg.norm(C[:,n1],axis=0),0.05),np.ones(7)]
        records.append(dict(p=p,n1=n1,l1=l1,n6=n6,l6=l6,U=U,bias=bias,rw=rw,C=C))
    # Original BASE indices identify corresponding nonlinear filters.
    keys=sorted(set(int(i) for rec in records for i in rec["n6"]))
    if not shared:
        assert len(sources)==1
    keymap={i:j for j,i in enumerate(keys)}
    K=np.zeros((len(keys),896));kb=np.zeros(len(keys))
    merge_errors=[]
    for i in keys:
        relevant=[rec for rec in records if i in rec["n6"]]
        masses=np.array([np.sum((rec["rw"]*rec["U"][:,i])**2) for rec in relevant])
        masses=np.maximum(masses,1e-12); masses/=masses.sum()
        K[keymap[i]]=sum(t*W[rec["p"]+"_conv6_w"][i].reshape(-1) for t,rec in zip(masses,relevant))
        kb[keymap[i]]=sum(t*W[rec["p"]+"_conv6_b"][i] for t,rec in zip(masses,relevant))
        if len(relevant)>1:
            aug=np.r_[K[keymap[i]],kb[keymap[i]]]
            merge_errors.append((i,*[float(np.linalg.norm(np.r_[W[rec["p"]+"_conv6_w"][i].reshape(-1),
                                                               W[rec["p"]+"_conv6_b"][i]]-aug))
                                    for rec in relevant]))
    Ts=[];Fs=[];bs=[];rws=[];start=0;linrows=[]
    for rec in records:
        p=rec["p"];U=rec["U"];l6=rec["l6"];n6=rec["n6"]
        T=U[:,l6]@W[p+"_conv6_w"][l6].reshape(len(l6),896)
        b=rec["bias"]+U[:,l6]@W[p+"_conv6_b"][l6]
        F=np.zeros((len(U),128))
        for i in n6:
            j=keymap[int(i)]
            F[:,j]=U[:,i]
            # ReLU(z)=z/2+|z|/2 gives a half-affine correction with a Lipschitz error bound.
            if affine_correction and sum(i in other["n6"] for other in records)>1:
                T+=0.5*U[:,i,None]*(W[p+"_conv6_w"][i].reshape(1,-1)-K[j])
                b+=0.5*U[:,i]*(W[p+"_conv6_b"][i]-kb[j])
        rec["start"]=start
        linrows.extend(range(start+len(rec["n1"]),start+len(U)))
        start+=len(U)
        Ts.append(T);Fs.append(F);bs.append(b);rws.append(rec["rw"])
    T=np.vstack(Ts);F=np.vstack(Fs);b=np.concatenate(bs);rw=np.concatenate(rws)
    u,s,v=np.linalg.svd(rw[:,None]*T,full_matrices=False)
    rank=min(127-len(keys),np.sum(s>1e-12))
    assert rank>=0 and len(F)+1<=128
    V=v[:rank];C=(u[:,:rank]*s[:rank])/rw[:,None]
    Tapprox=C@V
    convw=np.zeros((128,896));convb=np.zeros(128)
    convw[:len(keys)]=K;convb[:len(keys)]=kb
    # x5 is nonnegative: nonnegative kernels need no ReLU approximation.
    if rank:
        carrier=np.maximum(0,-V.min(axis=0))
        convw[len(keys):len(keys)+rank]=V+carrier[None,:]
        ci=len(keys)+rank
        convw[ci]=carrier
        F[:,len(keys):len(keys)+rank]=C
        F[:,ci]=-C.sum(axis=1)
    else:
        ci=len(keys)
    # Make all affine readout units nonnegative using one common fc1 carrier.
    linrows=np.array(linrows,dtype=int)
    carrier1=np.maximum(0,-F[linrows].min(axis=0))
    carrierb=max(0.,float(-b[linrows].min()))
    F[linrows]+=carrier1
    b[linrows]+=carrierb
    fc1w=np.zeros((128,128));fc1b=np.zeros(128)
    fc1w[:len(F)]=F;fc1b[:len(F)]=b
    fc1w[len(F)]=carrier1;fc1b[len(F)]=carrierb
    fc2w=np.zeros((16,128));fc2b=np.zeros(16)
    for rec in records:
        p=rec["p"];off=0 if p=="A" else 8
        st=rec["start"];n=len(rec["n1"])
        fc2w[off:off+8,st:st+n]=rec["C"][:,rec["n1"]]
        fc2w[off:off+8,st+n:st+n+7]=Q
        fc2w[off:off+8,len(F)]=-Q.sum(axis=1)
    ans={k[5:]:np.array(W[k],dtype=np.float64) for k in W
         if k.startswith("base_") and (k.startswith(tuple("base_conv"+str(i)+"_" for i in range(1,6))) or k=="base_attn_q")}
    ans.update(conv6_w=convw.reshape(128,128,7,1),conv6_b=convb,
               fc1_w=fc1w,fc1_b=fc1b,fc2_w=fc2w,fc2_b=fc2b)
    assert len(ans)==18
    assert all(x.dtype==np.float64 and np.isfinite(x).all() and np.max(np.abs(x))<=1e6 for x in ans.values())
    np.savez(path,**ans)
    print(path,"nonlinear conv6",len(keys),"affine rank",rank,
          "nonlinear fc1",sum(len(rec["n1"]) for rec in records),
          "max weight",max(np.max(np.abs(x)) for x in ans.values()))
    print("weighted affine relative residual",np.linalg.norm(rw[:,None]*(T-Tapprox))/np.linalg.norm(rw[:,None]*T))
    print("shared nonlinear filter errors",merge_errors)
    return dict(T=T,Tapprox=Tapprox,rw=rw,s=s,
                nonlinear_keys=np.array(keys),rank=np.array(rank),
                conv6_carrier=np.array(ci),fc1_carrier=np.array(len(F)))

if __name__=="__main__":
    W=np.load("/work/source_weights.npz")
    sets=np.load("/work/design_sets.npz")
    info=build(W,sets,["A","B"],"/work/answer.npz")
    np.savez("/work/merge_algebra.npz",**info)
    build(W,sets,["A"],"/work/control_A.npz",shared=False,affine_correction=False)
    build(W,sets,["B"],"/work/control_B.npz",shared=False,affine_correction=False)
'''
Path("/work/merge_design.py").write_text(script)
exec(compile(script,"/work/merge_design.py","exec"),{"__name__":"__main__"})
