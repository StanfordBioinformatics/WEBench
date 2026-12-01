# WHY: Derive channel-importance weights and inspect filter redundancy using tensors only.
import numpy as np
D=np.load("/work/source_weights.npz")
U=np.load("/work/balancing.npz")
out={}
for j in range(3):
    f2=D[f"m{j}_fc2_w"]
    f2=f2-f2.mean(axis=0,keepdims=True)
    s=np.sum(f2*f2,axis=0)
    out[f"m{j}_shead"]=s
    s=(D[f"m{j}_fc1_w"]**2).T@s
    out[f"m{j}_s6"]=s
    for l in range(6,1,-1):
        w=D[f"m{j}_conv{l}_w"]
        if l==4:
            v=np.zeros((96,96,3,3))
            for g in range(4):
                v[24*g:24*(g+1),24*g:24*(g+1)]=w[24*g:24*(g+1)]
            v[np.arange(96),np.arange(96),1,1]+=1
            w=v
        s=np.einsum("o,oihw->i",s,w*w)
        out[f"m{j}_s{l-1}"]=s
    print("MEMBER",j)
    for l,nxt in [(1,2),(2,3),(3,4),(5,6)]:
        w=D[f"m{j}_conv{l}_w"].reshape(D[f"m{j}_conv{l}_w"].shape[0],-1)
        u=U[f"m{j}_offset_before{nxt}"]
        rn=np.linalg.norm(w,axis=1)
        c=(w/rn[:,None])@(w/rn[:,None]).T
        np.fill_diagonal(c,-1)
        print("layer",l,"nearest cos q",
              np.round(np.quantile(c.max(axis=1),[0,.25,.5,.75,1]),3),
              "offset/row-norm corr",round(float(np.corrcoef(u,rn)[0,1]),3))
np.savez("/work/importance.npz",**out)
