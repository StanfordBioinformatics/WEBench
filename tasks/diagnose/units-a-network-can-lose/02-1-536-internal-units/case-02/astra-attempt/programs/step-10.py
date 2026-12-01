# WHY: Build global activation regions by halfspace feasibility, and provide exact modular rank certificates for kink preservation.
code = r'''
import numpy as np, scipy.optimize as so, itertools
D=np.load("/work/source_weights.npz")
E=np.load("/work/canonical1.npz")
G=E["G"]
A=np.c_[D["W1"],D["b1"]]
B=D["W2"]; w=D["W3"][0]; lo=D["lo"]; hi=D["hi"]
P=E["P"]
group=np.argmax(P,axis=1)//2
orientation=np.where(np.argmax(P,axis=1)%2==0,1,-1)
def region(seed, forced=None):
    rng=np.random.default_rng(seed)
    n=len(G); order=rng.permutation(n)
    forced={} if forced is None else forced
    order=np.r_[list(forced),[g for g in order if g not in forced]].astype(int)
    rows=[]; rhs=[]; signs=np.zeros(n,dtype=int)
    # t is a common positive l-infinity interior margin, not a prescribed input.
    for d in range(12):
        r=np.zeros(13); r[d]=1; r[12]=1; rows.append(r); rhs.append(hi[d])
        r=np.zeros(13); r[d]=-1; r[12]=1; rows.append(r); rhs.append(-lo[d])
    margin=None
    for g in order:
        pref=forced.get(int(g),int(rng.choice([-1,1])))
        attempts=[pref] if g in forced else [pref,-pref]
        for s in attempts:
            r=np.r_[-s*G[g,:12],np.abs(G[g,:12]).sum()]
            result=so.linprog(np.r_[np.zeros(12),-1.],
                A_ub=np.array(rows+[r]),b_ub=np.r_[rhs,s*G[g,-1]],
                bounds=[(None,None)]*12+[(0,None)],method="highs")
            if result.success and -result.fun>1e-10:
                rows.append(r); rhs.append(s*G[g,-1]); signs[g]=s
                margin=-result.fun
                break
        else:
            raise RuntimeError(("no open branch",g,margin))
    act=(signs[group]==orientation)
    Z=B[:,act]@A[act]
    Z[:,-1]+=D["b2"]
    return signs,act,Z,margin
def cell_constraints(signs):
    return -signs[:,None]*G[:,:12],signs*G[:,-1]
def affine_range(z,signs):
    aa,bb=cell_constraints(signs)
    r1=so.linprog(z[:12],A_ub=aa,b_ub=bb,bounds=list(zip(lo,hi)),method="highs")
    r2=so.linprog(-z[:12],A_ub=aa,b_ub=bb,bounds=list(zip(lo,hi)),method="highs")
    assert r1.success and r2.success
    return r1.fun+z[-1],-r2.fun+z[-1]
def integerize(M):
    den=max(float(v).as_integer_ratio()[1] for v in M.ravel())
    V=M*den
    assert np.all(V==np.rint(V)) and np.max(np.abs(V))<2**52
    return V.astype(np.int64)
def rank_mod(M,p=65521):
    M=np.array(M,dtype=np.int64)%p
    row=0
    for col in range(M.shape[1]):
        ids=np.flatnonzero(M[row:,col])
        if not len(ids): continue
        k=row+ids[0]; M[[row,k]]=M[[k,row]]
        M[row]=(M[row]*pow(int(M[row,col]),-1,p))%p
        for i in range(row+1,len(M)):
            M[i]=(M[i]-M[i,col]*M[row])%p
        row+=1
        if row==len(M): break
    return row
def kink_rank_certificate(Z,j,p=65521):
    # Real rank is at least rank modulo a prime for these exact dyadic forms.
    V=integerize(Z)%p; GG=G.astype(np.int64)%p
    pivot=int(np.flatnonzero(V[j])[0])
    coords=np.array([i for i in range(13) if i!=pivot])
    qa=(V[j,pivot]*GG[:,coords]-GG[:,pivot,None]*V[j,coords])%p
    other=np.array([r for r in range(768) if r!=j])
    qc=(V[j,pivot]*V[other][:,coords]-V[other,pivot,None]*V[j,coords])%p
    if np.any(np.all(qa==0,axis=1)):
        return False,["first-form proportional to kink"]
    i,k=np.triu_indices(len(G),1)
    exceptions=[]; tested=0
    for start in range(0,len(i),1024):
        ii=i[start:start+1024]; kk=k[start:start+1024]
        aa=qa[ii]; bb=qa[kk]
        normal=np.cross(aa[:,:3],bb[:,:3])%p
        scores=(normal@qc[:,:3].T)%p
        rr,cc=np.nonzero(scores==0)
        badspan=np.flatnonzero(np.all(normal==0,axis=1))
        for t in badspan:
            if rank_mod([aa[t],bb[t]],p)<2:
                exceptions.append(("first span",int(ii[t]),int(kk[t])))
        for r,c in zip(rr,cc):
            if rank_mod([aa[r],bb[r],qc[c]],p)<3:
                exceptions.append(("replacement",int(other[c]),int(ii[r]),int(kk[r])))
        tested+=scores.size
    return not exceptions, {"minor_tests":tested,"exceptions":exceptions[:30],"exception_count":len(exceptions)}
'''
open("/work/region_proofs.py","w").write(code)
exec(code)
import time
start=time.time()
signs,act,Z,margin=region(1103,forced={43:1})
print("cell margin",margin,"active first units",act.sum(),"build seconds",time.time()-start)
for j in [403,438,0,1,2,3,4,5,6,7,8,9]:
    ran=affine_range(Z[j],signs)
    print("row",j,"regional range",ran)
    if ran[0]<-1e-6 and ran[1]>1e-6:
        ok,info=kink_rank_certificate(Z,j)
        print("kink rank certificate",j,ok,info,"elapsed",time.time()-start)
        if ok:
            np.savez("/work/region_0.npz",signs=signs,act=act,Z=Z,margin=margin,kink=j)
            break
else:
    np.savez("/work/region_0.npz",signs=signs,act=act,Z=Z,margin=margin,kink=-1)
