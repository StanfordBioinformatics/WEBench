# WHY: Construct a merged network by optimizing a weight-only filter-reconstruction objective under the exact channel budget.
import numpy as np
D=np.load("/work/source_weights.npz")
M=np.load("/work/weight_masks_initial.npz")
C=np.load("/work/classification_weight_stats.npz")
mu=np.load("/work/weight_center.npy")
center=np.repeat(mu,7)
R={}
sal={}
protect={}
for p in ["A","B"]:
    w=D[p+"_conv6_w"].reshape(128,-1)
    m=w@center+D[p+"_conv6_b"]
    margin=m/np.linalg.norm(w,axis=1)
    R[p]=np.c_[w,m]
    sal[p]=C[p+"_classification_delta"]**2/(1+np.maximum(-margin,0)**2)**2
    protect[p]=(D[p+"_conv6_w"]-D["base_conv6_w"]).sum((1,2,3))>3
energy={p:np.sum(R[p]**2,axis=1) for p in ["A","B"]}
normalizer={p:np.sum(sal[p]*energy[p]) for p in ["A","B"]}
sA=sal["A"]/normalizer["A"]; sB=sal["B"]/normalizer["B"]
kernelcos=np.sum(R["A"][:,:-1]*R["B"][:,:-1],1)/np.linalg.norm(R["A"][:,:-1],axis=1)/np.linalg.norm(R["B"][:,:-1],axis=1)

def solve(balance, allow_share=True):
    records=[]
    for i in range(128):
        ra,rb=R["A"][i],R["B"][i]
        ea,eb=energy["A"][i],energy["B"][i]
        # option: number of channels, A tensor error, B tensor error, representation
        opts=[]
        if not protect["A"][i] and not protect["B"][i]:
            opts.append((0,ea,eb,("drop",)))
        if not protect["B"][i]:
            opts.append((1,0.,eb,("A",)))
        if not protect["A"][i]:
            opts.append((1,ea,0.,("B",)))
        if allow_share and kernelcos[i]>=.85 and not (protect["A"][i] or protect["B"][i]):
            ta,tb=balance*sA[i],sB[i]/balance
            z=np.stack([np.sqrt(ta)*ra,np.sqrt(tb)*rb])
            ev,u=np.linalg.eigh(z@z.T)
            v=u[:,-1]@z/np.sqrt(max(ev[-1],1e-30))
            if ra@v<0: v=-v
            aa,ab=ra@v,rb@v
            if aa>0 and ab>0:
                epa=max(0.,ea-aa*aa); epb=max(0.,eb-ab*ab)
                opts.append((1,epa,epb,("share",v,aa,ab)))
        opts.append((2,0.,0.,("split",)))
        records.append(opts)
    dp=np.full(129,np.inf); dp[0]=0
    history=[]
    for i,opts in enumerate(records):
        ndp=np.full(129,np.inf); parent=np.full(129,-1,dtype=int)
        for j,(n,ea,eb,rep) in enumerate(opts):
            cost=balance*sA[i]*ea+sB[i]*eb/balance
            vals=dp[:129-n]+cost
            better=vals<ndp[n:]
            ndp[n:][better]=vals[better]
            parent[n:][better]=j
        history.append(parent)
        dp=ndp
    budget=128
    choices=[None]*128
    for i in range(127,-1,-1):
        j=history[i][budget]
        choices[i]=records[i][j]
        budget-=choices[i][0]
    assert budget==0
    errA=sum(sA[i]*c[1] for i,c in enumerate(choices))
    errB=sum(sB[i]*c[2] for i,c in enumerate(choices))
    return max(errA,errB),errA,errB,choices

def build(choices,filename):
    out={k[5:]:np.array(D[k],dtype=np.float64) for k in D.files if k.startswith("base_")}
    out["conv6_w"]=np.zeros_like(out["conv6_w"])
    out["conv6_b"]=np.zeros_like(out["conv6_b"])
    out["fc1_w"]=np.zeros((128,128))
    out["fc1_b"]=np.r_[D["A_fc1_b"][M["A_fc1_live_guess"]],D["B_fc1_b"][M["B_fc1_live_guess"]]]
    out["fc2_w"]=np.zeros((16,128))
    out["fc2_w"][:8,:64]=D["A_fc2_w"][:,M["A_fc1_live_guess"]]
    out["fc2_w"][8:,64:]=D["B_fc2_w"][:,M["B_fc1_live_guess"]]
    out["fc2_b"]=np.r_[D["A_fc2_b"],D["B_fc2_b"]]
    slot=0; mapping=[]
    for i,c in enumerate(choices):
        kind=c[3][0]
        if kind=="drop": continue
        if kind=="share":
            _,v,aa,ab=c[3]
            out["conv6_w"][slot]=v[:-1].reshape(128,7,1)
            out["conv6_b"][slot]=v[-1]-v[:-1]@center
            out["fc1_w"][:64,slot]=aa*D["A_fc1_w"][M["A_fc1_live_guess"],i]
            out["fc1_w"][64:,slot]=ab*D["B_fc1_w"][M["B_fc1_live_guess"],i]
            mapping.append((slot,i,kind,float(aa),float(ab)))
            slot+=1
        else:
            for p in (["A","B"] if kind=="split" else [kind]):
                sl=slice(0,64) if p=="A" else slice(64,128)
                out["conv6_w"][slot]=D[p+"_conv6_w"][i]
                out["conv6_b"][slot]=D[p+"_conv6_b"][i]
                out["fc1_w"][sl,slot]=D[p+"_fc1_w"][M[p+"_fc1_live_guess"],i]
                mapping.append((slot,i,p,1.,0.))
                slot+=1
    assert slot==128
    np.savez(filename,**{k:np.asarray(v,dtype=np.float64) for k,v in out.items()})
    return mapping

results={}
for allow_share,label in [(False,"prune"),(True,"share")]:
    best=None
    for balance in np.geomspace(.25,4,65):
        r=solve(balance,allow_share)
        if best is None or r[0]<best[0]:
            best=(*r,balance)
    score,eA,eB,choices,balance=best
    fn="/work/answer.npz" if allow_share else "/work/prune_reference.npz"
    mapping=build(choices,fn)
    counts={kind:sum(c[3][0]==kind for c in choices) for kind in ["drop","A","B","share","split"]}
    print(label,"balance",balance,"normalized weight errors",eA,eB,"options",counts)
    print("A represented",sum(c[3][0] in ["A","share","split"] for c in choices),
          "B represented",sum(c[3][0] in ["B","share","split"] for c in choices))
    print("shared indices",[i for i,c in enumerate(choices) if c[3][0]=="share"])
    print("A omitted",[i for i,c in enumerate(choices) if c[3][0] in ["drop","B"]])
    print("B omitted",[i for i,c in enumerate(choices) if c[3][0] in ["drop","A"]])
    results[label+"_kinds"]=np.array([c[3][0] for c in choices])
    results[label+"_weight_errors"]=np.array([eA,eB])
    if allow_share:
        np.save("/work/final_slot_mapping.npy",np.array(mapping,dtype=object),allow_pickle=True)
np.savez("/work/construction_stats.npz",**results)
print("source normalizers",normalizer)
print("Wrote /work/answer.npz and /work/prune_reference.npz")
