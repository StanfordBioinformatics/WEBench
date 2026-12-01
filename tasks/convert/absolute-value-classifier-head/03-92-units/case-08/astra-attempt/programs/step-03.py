# WHY: Derive compression groups and affine-remainder spectra from weights,
# and bound canceled absolute terms using permitted second moments.
import numpy as np
z=np.load("/work/source_arrays.npz"); mom=np.load("/work/moments.npz")
S=z["src_W"]; b=z["src_b"]; A=z["src_A"]; mu=mom["mu"]; cov=mom["cov"]
B=np.column_stack([S,b]); n=np.linalg.norm(B,axis=1); U=B/n[:,None]
H=np.empty((129,129)); H[:128,:128]=cov+np.outer(mu,mu)
H[:128,128]=mu; H[128,:128]=mu; H[128,128]=1
pairs=[]; used=set()
for i in range(128):
    for j in range(i+1,128):
        if abs(U[i]@U[j])>1-.02**2/2:
            pairs.append((i,j)); used.update([i,j])
cancel=[]; merge=[]
for i,j in pairs:
    if (A[:,i]@A[:,j])<0: cancel.append((i,j))
    else: merge.append((i,j))
high=np.flatnonzero(b/np.linalg.norm(S,axis=1)>1.5)
print("merges",merge)
print("cancellations",cancel)
print("high bias",high.tolist())
print("unique ordinary groups, including unit 108:",
      128-len(merge)-2*len(cancel)-len(high))
for drop108 in [False,True]:
    included=np.ones(128); included[high]=2
    if drop108: included[108]=0
    L=.5*(A*included)@S
    print("L drop108 =",drop108)
    print("  singular values",np.linalg.svd(L,compute_uv=False))
    eig,vec=np.linalg.eigh(cov)
    sqrtcov=(vec*np.sqrt(np.maximum(eig,0)))@vec.T
    print("  covariance-scaled singular values",np.linalg.svd(L@sqrtcov,compute_uv=False))
    print("  constant norm",np.linalg.norm(z["src_c"]+.5*(A*included)@b))
print("Cancellation absolute-part RMS bounds (logit units):")
for i,j in cancel:
    p=.5*A[:,i]*n[i]; q=.5*A[:,j]*n[j]
    ui=U[i]; uj=U[j]
    if ui@uj<0: uj=-uj
    rms=lambda v: np.sqrt(max(0,v@H@v))
    bd=(.5*np.linalg.norm(p+q)*(rms(ui)+rms(uj))+
        .5*np.linalg.norm(p-q)*rms(ui-uj))/np.sqrt(12)
    print((i,j),"norm combined output",np.linalg.norm(p+q),"RMS bound",bd,
          "weight-only bound coefficient", .5*np.linalg.norm(p-q)*np.linalg.norm(ui-uj))
print("High-bias input matrix singular values",np.linalg.svd(S[high]/np.linalg.norm(S[high],axis=1)[:,None],compute_uv=False))
np.savez("/work/structure.npz",merge=np.asarray(merge),cancel=np.asarray(cancel),
         high=high,H=H)
