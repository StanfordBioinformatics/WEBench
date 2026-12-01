# WHY: Compare weight-only natural-image spectral priors and inspect the
# kernel energy lost when projecting onto the central three pixels.
import numpy as np
from scipy.optimize import nnls

z = np.load("/work/source_weights.npz")
w = z["conv1_w"]
b = z["conv1_b"]
coords = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)], float)
d2 = ((coords[:,None]-coords[None,:])**2).sum(-1)
sel = np.array([6,7,8])
# Orthonormal luminance and two chromatic directions.
U = np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
U /= np.linalg.norm(U,axis=1)[:,None]
wc = np.einsum("kc,ocij->okij", U, w).reshape(32,3,15)
scales = np.array([.5,1.,2.,4.,8.,16.,32.])
Ks = np.exp(-d2[None,:,:]/(2*scales[:,None,None]**2))
print("DC and first spatial moments in luminance/RG/BY coordinates:")
for o in range(32):
    dc = wc[o].sum(-1)
    mx = wc[o] @ coords[:,1]
    my = wc[o] @ coords[:,0]
    print(o, "DC", np.round(dc,3), "dx",np.round(mx,3), "dy",np.round(my,3))

records = []
for exponent in [1.8,2.0,2.2,2.4,2.6,2.8,3.0]:
    a = scales**(exponent-2)
    a /= a.sum()
    K = np.einsum("s,sij->ij",a,Ks)
    # Equal folded-filter variance is only a heuristic weight-space metric.
    E = np.einsum("oci,ij,ocj->oc",wc,K,wc)
    amps, _ = nnls(E,np.ones(32))
    energies = E @ amps
    cv = np.std(energies)/np.mean(energies)
    records.append((exponent,cv,*amps))
    print("exponent",exponent,"channel variances",np.round(amps,4),
          "energy mean/std",round(energies.mean(),4),round(energies.std(),4))
print("Full covariance basis NNLS, weights only:")
A = np.einsum("oci,sij,ocj->ocs",wc,Ks,wc).reshape(32,-1)
a,err = nnls(A,np.ones(32))
print("coefficients (L,RG,BY x scales):\n",np.round(a.reshape(3,-1),4))
print("energies:",np.round(A@a,3))
print("residual norm:",err)

# DC-constrained projection, using the stated exponent-2.2 prior.
a = scales**.2
a /= a.sum()
K = np.einsum("s,sij->ij",a,Ks)
Ktt = K[np.ix_(sel,sel)]
Kts = K[sel]
P = np.linalg.solve(Ktt,Kts)
q = np.linalg.solve(Ktt,np.ones(3))
P += np.outer(q/q.sum(), np.ones(15)-P.sum(axis=0))
small = np.einsum("ij,ocj->oci",P,wc)
Es = np.einsum("oci,ij,ocj->oc",wc,K,wc)
Et = np.einsum("oci,ij,ocj->oc",small,Ktt,small)
print("DC-constrained projection map:\n",np.round(P,3))
print("Filter energy retention by color direction:")
for o in range(32):
    print(o, np.round(Et[o]/np.maximum(Es[o],1e-12),3))
np.savez("/work/metric_analysis.npz", coords=coords, U=U, scales=scales,
         Ks=Ks, wc=wc, records=np.array(records), basis_coefficients=a)
