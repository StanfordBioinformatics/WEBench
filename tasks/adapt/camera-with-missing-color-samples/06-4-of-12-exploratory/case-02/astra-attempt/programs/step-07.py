# WHY: Build the final analytic adaptation. Preserve 91 projected nonlinear
# features, expose four camera measurements and a constant, and fold the
# wider-field linear correction into conv2. No behavior-based fitting.
import numpy as np
Z=np.load("/work/source_weights.npz")
P=np.load("/work/projection.npz")
MC=np.load("/work/mean_correction.npz")
WP=np.load("/work/wide_projection.npz")
D={k:Z[k].astype(np.float64).copy() for k in Z.files if k!="cam_resp"}

F=Z["conv1_w"].reshape(96,12)
scale=Z["bn1_g"]/np.sqrt(Z["bn1_var"]+1e-5)
B=scale[:,None]*F
T=P["projection"]; A=P["camera"]
mu=np.repeat(P["mu"],4)
qmean=A@mu+2*(A.sum(axis=1)-1)
offset=mu-T@qmean

# Local posterior affine map, folded into conv1 and BN1.
D["conv1_w"][:]=0
D["conv1_w"][:,0]=(F@T).reshape(96,2,2)
D["bn1_mean"]=Z["bn1_mean"]-F@offset

reserve=WP["reserve"].astype(int)
raw=reserve[:4]; const=int(reserve[4])
alpha=WP["alpha"].copy()
alpha[reserve]=0
D["conv2_w"]=Z["conv2_w"]*alpha[None,:,None,None]

# Four nonnegative channels equal standardized camera channel 0 plus 2 = 4*y.
for s,j in enumerate(raw):
    D["conv1_w"][j]=0
    D["conv1_w"][j,0,s//2,s%2]=1
    D["bn1_g"][j]=1
    D["bn1_b"][j]=2
    D["bn1_mean"][j]=0
    D["bn1_var"][j]=1-1e-5

# Fifth reserved channel is exactly constant one, before conv2 padding.
D["conv1_w"][const]=0
D["bn1_g"][const]=1
D["bn1_b"][const]=1
D["bn1_mean"][const]=0
D["bn1_var"][const]=1-1e-5

BT=B@T
smean=qmean+2
m0=MC["original_marginal_mean"]
m1=MC["projected_marginal_mean"]
d1=WP["d1"]
linear_error=0.
constant_error=0.
for g,(h,w) in enumerate((h,w) for h in range(5) for w in range(3)):
    old=Z["conv2_w"][:,:,h,w]
    kept=old*alpha[None,:]
    local_linear=kept@(d1[:,None]*BT)
    target=WP["linear_global"][:,4*g:4*g+4]
    correction=target-local_linear
    D["conv2_w"][:,raw,h,w]=correction
    constant=old@m0-kept@m1-correction@smean
    D["conv2_w"][:,const,h,w]=constant
    linear_error=max(linear_error,np.max(np.abs(local_linear+correction-target)))
    constant_error=max(constant_error,np.max(np.abs(
        kept@m1+correction@smean+constant-old@m0)))

np.savez("/work/wide_corrected.npz",**D)
np.savez("/work/answer.npz",**D)
print("Linear coefficient identity error:",linear_error)
print("Constant/mean identity error:",constant_error)
print("Reserved channels:",reserve)
print("Maximum absolute submitted entry:",max(np.abs(a).max() for a in D.values()))
print("Array count:",len(D))
print("All float64 and finite:",all(a.dtype==np.float64 and np.isfinite(a).all() for a in D.values()))
print("Unchanged layers after conv2:",
      all(np.array_equal(D[k],Z[k]) for k in D
          if not (k.startswith("conv1") or k.startswith("bn1") or k=="conv2_w")))
