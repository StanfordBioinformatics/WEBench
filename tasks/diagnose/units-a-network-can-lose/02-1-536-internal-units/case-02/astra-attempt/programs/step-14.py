# WHY: Certify positivity of the six narrow-support second-layer units and exclude cancellation partners using exact regional affine coefficients.
exec(open("/work/region_proofs.py").read())
import scipy.sparse as sp, time
T=np.load("/work/relax_data.npz")
Gn=T["G"]; Qn=T["Q"]; F=T["F"]
def positive_region(j,seed):
    pos=np.flatnonzero(Qn[j]>0); neg=np.flatnonzero(Qn[j]<0)
    best=(-np.inf,None,None)
    ep=sp.hstack([sp.csr_matrix(Gn[neg,:12]),-sp.eye(len(neg))],format="csr")
    eb=-Gn[neg,-1]
    for bits in itertools.product([0,1],repeat=len(pos)):
        ff=F[j]+(Qn[j,pos]*np.array(bits))@Gn[pos]
        r=so.linprog(np.r_[-ff[:12],-Qn[j,neg]],A_ub=ep,b_ub=eb,
                     bounds=list(zip(lo,hi))+[(0,None)]*len(neg),method="highs")
        assert r.success
        maximum=-r.fun+ff[-1]
        if maximum>best[0]: best=(maximum,bits,ff)
    maximum,bits,ff=best; assert maximum>0
    eps=maximum/2
    base=sp.hstack([ep,sp.csr_matrix((len(neg),1))],format="csr")
    base=sp.vstack([base,sp.csr_matrix(np.r_[-ff[:12],-Qn[j,neg],0][None,:])],format="csr")
    rhs=np.r_[eb,ff[-1]-eps]
    box=[]
    for d in range(12):
        r=np.zeros(13+len(neg)); r[d]=1; r[-1]=1; box.append(r)
        r=np.zeros(13+len(neg)); r[d]=-1; r[-1]=1; box.append(r)
    base=sp.vstack([base,sp.csr_matrix(box)],format="csr")
    rhs=np.r_[rhs,np.array([[hi[d],-lo[d]] for d in range(12)]).ravel()]
    bounds=[(None,None)]*12+[(0,None)]*(len(neg)+1)
    objective=np.r_[np.zeros(12+len(neg)),-1.]
    rng=np.random.default_rng(seed); signs=np.zeros(len(G),int)
    for g in rng.permutation(len(G)):
        pref=int(rng.choice([-1,1]))
        for s in [pref,-pref]:
            rr=np.r_[-s*G[g,:12],np.zeros(len(neg)),np.abs(G[g,:12]).sum()]
            trial=sp.vstack([base,sp.csr_matrix(rr[None,:])],format="csr")
            r=so.linprog(objective,A_ub=trial,b_ub=np.r_[rhs,s*G[g,-1]],
                         bounds=bounds,method="highs")
            if r.success and -r.fun>1e-10:
                base=trial; rhs=np.r_[rhs,s*G[g,-1]]
                signs[g]=s; margin=-r.fun
                break
        else:
            raise RuntimeError(("no full-dimensional branch",j,g))
    act=signs[group]==orientation
    Z=B[:,act]@A[act]; Z[:,-1]+=D["b2"]
    return signs,act,Z,margin,maximum,eps,bits
state=load_state(); start=time.time()
for j in [129,303,377,595,632,658]:
    signs,act,Z,margin,maximum,eps,bits=positive_region(j,7000+j)
    ranges=region_evidence(signs,Z)
    assert ranges[j,1]>1e-6
    apply_region(state,act,Z,ranges,-1)
    np.savez(f"/work/positive_region_{j}.npz",signs=signs,act=act,Z=Z,margin=margin,ranges=ranges,
             maximum=maximum,threshold=eps,positive_branch=bits)
    save_state(state)
    print("row",j,"global maximum",maximum,"cell margin",margin,"regional range",ranges[j].tolist(),
          "remaining unproved-active",np.flatnonzero(state[3]).tolist(),
          "remaining pair count",state[4].sum()//2,"elapsed",round(time.time()-start,2),flush=True)
print("final second single candidates",np.flatnonzero(state[3]).tolist())
print("final second pair candidates",np.transpose(np.nonzero(np.triu(state[4],1))).tolist())
