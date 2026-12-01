# WHY: Construct the target by weight-only algebra, SVD pair merging, and box-certified affine encoding.
import numpy as np
S=W["src_W"]; b=W["src_b"]; A=W["src_A"]; c=W["src_c"]
lo=W["box_lo"]; hi=W["box_hi"]
Z=np.column_stack([S,b]); n=np.linalg.norm(Z,axis=1)
st=np.load("/work/structure.npz"); pairs=st["pairs"]
fs=np.load("/work/feature_stats.npz"); mu=fs["mean"]; cov=fs["cov"]
H=np.empty((129,129)); H[:128,:128]=cov+np.outer(mu,mu)
H[:128,128]=mu; H[128,:128]=mu; H[128,128]=1
def normH(z):
    return np.sqrt(max(float(z@H@z),0.0))
cancel=[]; regular=[]
for i,j in pairs:
    ac=A[:,i]@A[:,j]/np.linalg.norm(A[:,i])/np.linalg.norm(A[:,j])
    (cancel if ac<-.99 else regular).append((int(i),int(j)))
pos=set(map(int,st["pos"])); neg=set(map(int,st["neg"]))
sd=np.sqrt(np.einsum("ij,jk,ik->i",S,cov,S)); m=S@mu+b
risk={i:np.linalg.norm(A[:,i])*max(0,3.5*sd[i]-abs(m[i])) for i in pos|neg}
retain=set(sorted(risk,key=risk.get,reverse=True)[:4])
linearized=(pos|neg)-retain
print("cancel pairs",cancel)
print("retained biased units", sorted(retain))
print("ellipsoid hinge-risk bounds",sorted(risk.items(),key=lambda v:-v[1]))
print("linearized units",sorted(linearized))
rows=[]; cols=[]; pair_bounds=[]
used=set()
for i,j in regular:
    sg=1.0 if Z[i]@Z[j]>=0 else -1.0
    Zi=Z[i]; Zj=sg*Z[j]
    M=.5*(np.outer(A[:,i],Zi)+np.outer(A[:,j],Zj))
    u,s,vh=np.linalg.svd(M,full_matrices=False)
    out=u[:,0]
    if out@A[:,i]<0:
        out=-out
    row=out@M
    rows.append(row); cols.append(out)
    # A conservative moment bound: residual output directions plus the triangle-inequality gap.
    a=float(out@A[:,i]); aa=float(out@A[:,j])
    assert a>0 and aa>0
    er1=A[:,i]-a*out; er2=A[:,j]-aa*out
    cross=min(a,aa)*normH(Zi-Zj)
    bound=.5*(np.linalg.norm(er1)*normH(Zi)+np.linalg.norm(er2)*normH(Zj))+cross
    pair_bounds.append(bound)
    used.update((i,j))
cancel_bounds=[]
for i,j in cancel:
    used.update((i,j))
    Q=np.column_stack([A[:,i]*n[i], A[:,j]*n[j]])
    u,s,vh=np.linalg.svd(Q,full_matrices=False)
    out=u[:,0]; alpha=out@Q
    E=Q-np.outer(out,alpha)
    zi=Z[i]/n[i]; zj=Z[j]/n[j]
    if zi@zj<0: zj=-zj
    assert alpha[0]*alpha[1]<0
    zz=abs(alpha[0])*zi-abs(alpha[1])*zj
    bd=.5*(normH(zz)+np.linalg.norm(E[:,0])*normH(zi)+np.linalg.norm(E[:,1])*normH(zj))
    cancel_bounds.append(bd)
    print("discarded pair moment L2 bound",i,j,bd,"per-logit",bd/np.sqrt(12))
L=.5*A@S
k=c+.5*A@b
for i in sorted(linearized):
    sg=1 if i in pos else -1
    L+=.5*sg*np.outer(A[:,i],S[i])
    k+=.5*sg*A[:,i]*b[i]
for i in range(128):
    if i not in used and i not in linearized:
        rows.append(Z[i].copy()); cols.append(.5*A[:,i])
R=np.array(rows); C0=np.column_stack(cols)
print("nonlinear units",len(rows))
assert len(rows)==84
lower=np.maximum(L,0)@lo+np.minimum(L,0)@hi
offset=1.0-lower
V=np.vstack([R[:,:128],L]).astype(np.float64)
d=np.concatenate([R[:,128],offset]).astype(np.float64)
C=np.column_stack([C0,np.eye(12)]).astype(np.float64)
e=(k-offset).astype(np.float64)
np.savez("/work/answer.npz",V=V,d=d,C=C,e=e)
np.savez("/work/design_details.npz",regular=np.array(regular),cancel=np.array(cancel),
         retain=np.array(sorted(retain)),linearized=np.array(sorted(linearized)),
         affine_L=L,affine_k=k)
print("merge L2 bounds sum, per-logit",sum(pair_bounds),sum(pair_bounds)/np.sqrt(12))
print("discard L2 bounds sum, per-logit",sum(cancel_bounds),sum(cancel_bounds)/np.sqrt(12))
print("largest entry",max(np.max(abs(x)) for x in [V,d,C,e]))
# Prepare genuine supplied inputs for EXECUTE, without computing any activations.
np.save("/work/calibration_inputs.npy",W["calibration"])
np.save("/work/probe_000.npy",W["calibration"][:8])
