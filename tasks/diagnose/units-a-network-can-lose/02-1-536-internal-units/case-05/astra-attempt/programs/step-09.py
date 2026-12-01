# WHY: Certify that a crossing second-layer kink cannot be recreated by deleting up to two first-layer units, using exact finite-field rank tests on symbolic affine coefficients.
import numpy as np,time
D=np.load("/work/weights.npz"); Q=np.load("/work/canonical.npz"); C=np.load("/work/cell0.npz")
R,T=C["R"],Q["T"]
den=1
while np.any(R*den!=np.rint(R*den)): den*=2
RI=np.rint(R*den).astype(np.int64)
p=65521
j=2
anchor=RI[j]%p
pivot=int(np.flatnonzero(anchor)[0])
keep=np.array([k for k in range(13) if k!=pivot])
anchor_tail=(anchor[keep]*pow(int(anchor[pivot]),-1,p))%p
def project(M):
    M=M.astype(np.int64)%p
    return (M[:,keep]-M[:,pivot,None]*anchor_tail)%p
B=project(RI); V=project(T)
print("anchor",j,"den",den,"projected-zero rows",np.flatnonzero(np.all(B==0,axis=1)).tolist())
g,h=np.triu_indices(len(T),1)
X,Y=V[g],V[h]
cross=np.c_[X[:,1]*Y[:,2]-X[:,2]*Y[:,1],
            X[:,2]*Y[:,0]-X[:,0]*Y[:,2],
            X[:,0]*Y[:,1]-X[:,1]*Y[:,0]]%p
badcross=np.flatnonzero(np.all(cross==0,axis=1))
print("initial projection-degenerate form pairs",len(badcross))
rowidx=np.flatnonzero(np.any(B!=0,axis=1))
hits=[]
for start in range(0,len(g),2048):
    end=min(start+2048,len(g))
    z=(B[rowidx,:3]@cross[start:end].T)%p
    rr,cc=np.where(z==0)
    hits.extend(zip(rowidx[rr].tolist(),(cc+start).tolist()))
print("initial candidate rank exceptions",len(hits))
def rankmod(M):
    M=M.copy()%p; r=0
    for c in range(M.shape[1]):
        ids=np.flatnonzero(M[r:,c])
        if not len(ids): continue
        t=r+ids[0]; M[[r,t]]=M[[t,r]]
        M[r]=M[r]*pow(int(M[r,c]),-1,p)%p
        for k in range(r+1,len(M)):
            if M[k,c]: M[k]=(M[k]-M[k,c]*M[r])%p
        r+=1
        if r==len(M): break
    return r
exceptions=[]
for r,k in hits:
    if rankmod(np.stack([B[r],V[g[k]],V[h[k]]]))<3:
        exceptions.append((int(r),int(g[k]),int(h[k])))
dep=[]
for k in badcross:
    if rankmod(np.stack([V[g[k]],V[h[k]]]))<2:
        dep.append((int(g[k]),int(h[k])))
print("full-rank exceptions",len(exceptions),exceptions[:30])
print("dependent projected form pairs",len(dep),dep[:30])
np.savez("/work/anchor0.npz",j=j,p=p,pivot=pivot,den=den,RI=RI,V=V,B=B,
         exceptions=np.array(exceptions,dtype=int).reshape(-1,3),dependent=np.array(dep,dtype=int).reshape(-1,2))
