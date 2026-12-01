# WHY: Construct the stated analytic conversion from weight tensors, and calculate moment-based Lipschitz bounds without running either network.
import numpy as np, json
D=np.load("/work/source_arrays.npz"); M=np.load("/work/moments.npz")
S,b,A,c=D["src_W"],D["src_b"],D["src_A"],D["src_c"]
lo,hi=D["box_lo"],D["box_hi"]
mu,cov=M["mu"],M["cov"]
T=np.column_stack([S,b]); tn=np.linalg.norm(T,axis=1)
corr=(T/tn[:,None])@(T/tn[:,None]).T
pairs=[(j,i) for i in range(128) for j in range(i) if abs(corr[i,j])>.9999]
assert len(pairs)==30 and len(set(sum(([i,j] for i,j in pairs),[])))==60
cancel=[]; merge=[]
for i,j in pairs:
    ac=A[:,i]@A[:,j]/(np.linalg.norm(A[:,i])*np.linalg.norm(A[:,j]))
    (cancel if ac < -.99 else merge).append((i,j))
assert len(cancel)==5 and len(merge)==25
retained_high_margin=[6,25,43,68,89]
positive_linear=[5,10,23,37,56,78,79]
negative_linear=[104,123]
linear=positive_linear+negative_linear
signs=np.array([1.]*len(positive_linear)+[-1.]*len(negative_linear))

# ReLU identity retains the complete original affine half, including cancelled pairs.
F=.5*A@T
F+=.5*(A[:,linear]*signs)@T[linear]
F[:,-1]+=c

Vrows=[]; drows=[]; Ccols=[]
G=np.zeros((129,129))
G[:128,:128]=cov+np.outer(mu,mu)
G[:128,128]=mu; G[128,:128]=mu; G[128,128]=1.
def rms_weight(t):
    return np.sqrt(max(float(t@G@t),0.))
merge_bounds=[]
for i,j in merge:
    orient=1. if T[i]@T[j]>=0 else -1.
    R=np.stack([T[i],orient*T[j]])
    B=A[:,[i,j]]@R
    U,s,H=np.linalg.svd(B,full_matrices=False)
    t=H[0].copy(); a=U[:,0]*s[0]
    if t@T[i]<0:
        t=-t; a=-a
    assert a@A[:,i]>0
    Vrows.append(t[:-1]); drows.append(t[-1]); Ccols.append(.5*a)
    scales=R@t/(t@t)
    assert np.min(scales)>0
    residuals=R-scales[:,None]*t
    bound=(sum(np.linalg.norm(A[:,k])*rms_weight(r) for k,r in zip((i,j),residuals))
           +np.linalg.norm(A[:,[i,j]]@scales-a)*rms_weight(t))/(2*np.sqrt(12))
    merge_bounds.append(bound)

excluded=set(linear)
for p in pairs:
    excluded.update(p)
singletons=[i for i in range(128) if i not in excluded]
for i in singletons:
    Vrows.append(S[i].copy()); drows.append(float(b[i])); Ccols.append(.5*A[:,i])
assert len(Vrows)==84

# Each remaining unit is positive everywhere in the full supplied box.
L=F[:,:128]
minimum=np.maximum(L,0)@lo+np.minimum(L,0)@hi
shift=1.-minimum
for j in range(12):
    Vrows.append(L[j].copy()); drows.append(float(shift[j])); Ccols.append(np.eye(12)[:,j])
e=F[:,-1]-shift
V=np.array(Vrows,dtype=np.float64)
d=np.array(drows,dtype=np.float64)
C=np.array(Ccols,dtype=np.float64).T
assert V.shape==(96,128) and d.shape==(96,) and C.shape==(12,96) and e.shape==(12,)
assert all(np.all(np.isfinite(t)) and np.max(np.abs(t))<=1e12 for t in (V,d,C,e))
np.savez("/work/answer.npz",V=V,d=d,C=C,e=e)

cancel_bounds=[]
for i,j in cancel:
    k=T[j]@T[i]/(T[i]@T[i])
    assert k>0
    residual=T[j]-k*T[i]
    cancel_bounds.append((np.linalg.norm(A[:,j])*rms_weight(residual)+
                         np.linalg.norm(A[:,i]+k*A[:,j])*rms_weight(T[i]))/(2*np.sqrt(12)))
print("Merged pairs:",merge)
print("Cancelled absolute pairs:",cancel)
print("Singletons:",singletons)
print("Linearized positive:",positive_linear,"negative:",negative_linear)
print("Pair-merge moment-based RMS triangle bound:",sum(merge_bounds))
print("Cancelled-term moment-based RMS triangle bound:",sum(cancel_bounds))
print("Combined bound, EXCLUDING linearization error:",sum(merge_bounds)+sum(cancel_bounds))
print("Affine carrier box minima:",minimum+shift)
print("Largest parameter magnitude:",max(np.max(np.abs(t)) for t in (V,d,C,e)))
manifest=dict(merged_pairs=merge,cancelled_pairs=cancel,
              positive_linear=positive_linear,negative_linear=negative_linear,
              retained_high_margin=retained_high_margin,singletons=singletons)
with open("/work/design.json","w") as f: json.dump(manifest,f,indent=2)
# Fixed, input-only probe ordering; no network calculations.
order=np.random.default_rng(20260123).permutation(512)
np.save("/work/probe_order.npy",order)
for k in range(32):
    np.save(f"/work/probe_{k:02d}.npy",D["calibration"][order[8*k:8*k+8]])
print("Wrote /work/answer.npz and 32 eight-vector probe files.")
