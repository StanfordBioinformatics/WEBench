# WHY: Accumulate necessary conditions for silence from certified regional affine formulas and unique kinks.
extra = r'''
def region_evidence(signs,Z):
    aa,bb=cell_constraints(signs)
    xl=[]; xu=[]
    for d in range(12):
        c=np.eye(12)[d]
        r=so.linprog(c,A_ub=aa,b_ub=bb,bounds=list(zip(lo,hi)),method="highs")
        s=so.linprog(-c,A_ub=aa,b_ub=bb,bounds=list(zip(lo,hi)),method="highs")
        assert r.success and s.success
        xl.append(r.fun); xu.append(-s.fun)
    xl=np.array(xl); xu=np.array(xu)
    low=Z[:,-1]+np.maximum(Z[:,:12],0)@xl+np.minimum(Z[:,:12],0)@xu
    high=Z[:,-1]+np.maximum(Z[:,:12],0)@xu+np.minimum(Z[:,:12],0)@xl
    ranges=np.c_[low,high]
    for j in np.flatnonzero((low<=1e-6)&(high>=-1e-6)):
        ranges[j]=affine_range(Z[j],signs)
    return ranges
def apply_region(state,act,Z,ranges,j):
    first_single,first_pair,mixed_first,second_single,second_pair=state
    if j>=0:
        delta=(B[j]*act)[:,None]*A
        zero=np.all(delta==0,axis=1)
        first_single &= zero
        mixed_first &= zero
        signatures={}
        for i,d in enumerate(delta):
            signatures.setdefault(tuple(d.tolist()),[]).append(i)
        valid=np.zeros((768,768),bool)
        for i,d in enumerate(delta):
            valid[i,signatures.get(tuple((-d).tolist()),[])]=True
        first_pair &= valid
        second_single[j]=False
        second_pair[j,:]=False; second_pair[:,j]=False
    active=np.flatnonzero(ranges[:,1]>1e-6)
    weighted=w[:,None]*Z
    signatures={}
    for i,d in enumerate(weighted):
        signatures.setdefault(tuple(d.tolist()),[]).append(i)
    for i in active:
        second_single[i]=False
        valid=np.zeros(768,bool)
        for k in signatures.get(tuple((-weighted[i]).tolist()),[]):
            if w[i]*w[k]<0: valid[k]=True
        second_pair[i,:] &= valid
        second_pair[:,i] &= valid
    return state
def save_state(state):
    np.savez("/work/exclusion_state.npz",first_single=state[0],first_pair=state[1],
             mixed_first=state[2],second_single=state[3],second_pair=state[4])
def load_state():
    S=np.load("/work/exclusion_state.npz")
    return [S[k].copy() for k in ["first_single","first_pair","mixed_first","second_single","second_pair"]]
'''
with open("/work/region_proofs.py","a") as f: f.write(extra)
exec(open("/work/region_proofs.py").read())
import time
state=[np.ones(768,bool),~np.eye(768,dtype=bool),np.ones(768,bool),
       np.ones(768,bool),~np.eye(768,dtype=bool)]
R=np.load("/work/region_0.npz")
apply_region(state,R["act"],R["Z"],R["ranges"],int(R["kink"]))
start=time.time()
for cell in range(1,11):
    missing=np.flatnonzero(state[2])
    forced={}
    if len(missing):
        i=int(missing[0]); forced={int(group[i]):int(orientation[i])}
    signs,act,Z,margin=region(1103+cell,forced)
    ranges=region_evidence(signs,Z)
    crossings=np.flatnonzero((ranges[:,0]<-1e-6)&(ranges[:,1]>1e-6))
    j=-1
    for candidate in crossings:
        ok,info=kink_rank_certificate(Z,int(candidate))
        if ok: j=int(candidate); break
    if j<0:
        print("cell",cell,"NO CERTIFIED KINK",crossings.tolist())
    apply_region(state,act,Z,ranges,j)
    np.savez(f"/work/region_{cell}.npz",signs=signs,act=act,Z=Z,margin=margin,kink=j,ranges=ranges)
    save_state(state)
    print("cell",cell,"margin",margin,"kink",j,"first singles/mixed",state[2].sum(),
          "first pairs",state[1].sum()//2,"second unproved-active",state[3].sum(),
          "second pairs",state[4].sum()//2,"elapsed",round(time.time()-start,2),flush=True)
print("remaining first singles/mixed",np.flatnonzero(state[2]).tolist())
print("remaining first pairs",np.transpose(np.nonzero(np.triu(state[1],1))).tolist()[:50])
print("remaining second unproved-active",np.flatnonzero(state[3]).tolist())
print("remaining second pairs",np.transpose(np.nonzero(np.triu(state[4],1))).tolist()[:50])
