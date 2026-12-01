# WHY: Construct fixed candidates by weight-tensor SVDs and analytic box-safe affine encoding; no behavior-based fitting is used.
import numpy as np
from scipy.linalg import solve_triangular
z=np.load('/work/source_arrays.npz'); dec=np.load('/work/decomposition.npz'); st=np.load('/work/summaries.npz')
T,b,A,c,lo,hi=[z[k] for k in ['src_W','src_b','src_A','src_c','box_lo','box_hi']]
mu,cov=st['mu'],st['cov']; U=np.c_[T,b]
G=np.zeros((129,129)); G[:128,:128]=cov+np.outer(mu,mu)
G[:128,128]=mu;G[128,:128]=mu;G[128,128]=1
L=np.linalg.cholesky(G)
groups=dec['merge'].tolist()+[[int(i)] for i in dec['single']]
H=[]; O=[]
for g in groups:
    if len(g)==1:
        H.append(U[g[0]]);O.append(A[:,g[0]]/2);continue
    sg=np.sign(U[g]@U[g[0]])
    M=(A[:,g]*sg)@(U[g]@L)/2
    uu,ss,vv=np.linalg.svd(M,full_matrices=False)
    h=solve_triangular(L.T,vv[0],lower=False)
    H.append(h);O.append(uu[:,0]*ss[0])
H=np.array(H);O=np.array(O).T
Hwhite=H@L
ranked=[]
for i in range(len(H)):
    for j in range(i+1,len(H)):
        oc=O[:,i]@O[:,j]/np.linalg.norm(O[:,i])/np.linalg.norm(O[:,j])
        # The sign of a hidden direction is immaterial; keep the output-vector orientation fixed.
        # SVD signs in the base representation may flip both factors, so normalize below.
# Make each coefficient's orientation consistent with a source coefficient, flipping both factors is NOT valid for abs.
# Recover positive-scale output factors explicitly using projections of aligned source rows.
H=[];O=[]
for g in groups:
    dirs=U[g].copy(); sg=np.sign(dirs@dirs[0]); dirs*=sg[:,None]
    Mw=(A[:,g]@ (dirs@L))/2
    uu,ss,vv=np.linalg.svd(Mw,full_matrices=False)
    v=vv[0]
    if v@(dirs[0]@L)<0:v=-v
    h=solve_triangular(L.T,v,lower=False)
    coef=Mw@v
    H.append(h);O.append(coef)
H=np.array(H);O=np.array(O).T;Hwhite=H@L
for i in range(len(H)):
    for j in range(i+1,len(H)):
        oc=O[:,i]@O[:,j]/np.linalg.norm(O[:,i])/np.linalg.norm(O[:,j])
        if oc<.5: continue
        aa,bb=Hwhite[i].copy(),Hwhite[j].copy()
        if aa@bb<0:bb=-bb
        Mw=np.outer(O[:,i],aa)+np.outer(O[:,j],bb)
        uu,ss,vv=np.linalg.svd(Mw,full_matrices=False);v=vv[0]
        if v@aa<0:v=-v
        ai,aj=v@aa,v@bb
        if min(ai,aj)<=0:continue
        bound=np.linalg.norm(O[:,i])*np.linalg.norm(aa-ai*v)+np.linalg.norm(O[:,j])*np.linalg.norm(bb-aj*v)
        ranked.append((bound,i,j,v,Mw@v))
ranked.sort(key=lambda x:x[0])
selected=[];used=set()
for item in ranked:
    _,i,j,_,_=item
    if i not in used and j not in used:
        selected.append(item);used.update([i,j])
        if len(selected)==6:break
print('Fixed additional merges:')
for bound,i,j,_,_ in selected:print(groups[i],groups[j],'bound RMS',bound/np.sqrt(12))
B,k=dec['B'],dec['k']
ev,Q=np.linalg.eigh(cov);S=(Q*np.sqrt(np.maximum(ev,0)))@Q.T
ub,sb,vb=np.linalg.svd(B@S,full_matrices=False)
for merges in [0,3,4,5,6]:
    r=6+merges
    chosen=selected[:merges];exclude={i for _,i,j,_,_ in chosen}|{j for _,i,j,_,_ in chosen}
    hh=[H[i] for i in range(len(H)) if i not in exclude]
    oo=[O[:,i] for i in range(len(H)) if i not in exclude]
    for _,i,j,v,coef in chosen:
        hh.append(solve_triangular(L.T,v,lower=False));oo.append(coef)
    hh=np.array(hh);oo=np.array(oo).T
    left=ub[:,:r];right=left.T@B
    Br=left@right
    shift=1-(np.maximum(right,0)@lo+np.minimum(right,0)@hi)
    V=np.vstack([hh[:,:128],right])
    dd=np.r_[hh[:,128],shift]
    C=np.column_stack([oo,left])
    e=k+(B-Br)@mu-left@shift
    assert V.shape==(88,128) and C.shape==(12,88)
    name=f'/work/candidate_r{r}.npz'
    np.savez(name,V=V,d=dd,C=C,e=e)
    print(name,'nonlinear',len(hh),'affine rank',r,
          'affine residual moment RMS',np.sqrt(np.sum(sb[r:]**2)/12),
          'max abs parameter',max(np.abs(t).max() for t in [V,dd,C,e]))
np.savez('/work/constructed_base.npz',H=H,O=O,G=G)
# A fixed, seeded calibration subset, used only through EXECUTE below.
idx=np.random.default_rng(742).permutation(512)
np.save('/work/eval_indices.npy',idx)
for batch in range(32):
    np.save(f'/work/eval_{batch:02d}.npy',z['calibration'][idx[batch*8:(batch+1)*8]])
# Two-photo batches permit comparison of all five candidates and the source in one pass.
for batch in range(16):
    np.save(f'/work/compare_{batch:02d}.npy',z['calibration'][idx[batch*2:(batch+1)*2]])
