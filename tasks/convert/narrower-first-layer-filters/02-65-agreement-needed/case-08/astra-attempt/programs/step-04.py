# WHY: Write a DC-constrained, spectral-weighted 3x3 kernel approximation, restoring filter energy using only weight-space calculations.
import numpy as np
from scipy.linalg import solve

z = np.load("/work/source_weights.npz")
a = np.load("/work/projection_analysis.npz")
Q, sel = a["Q"], a["sel"]
w = z["conv1_w"]
wc = np.einsum("kc,ocuv->okuv", Q, w).reshape(32,3,15)

# Fixed analytic metric: average natural-image spectral slopes 2.2 and 2.5,
# with slightly smoother chromatic components and a bilinear-resizing envelope.
Cs = 0.5*(a["m3_Cs"] + a["m4_Cs"])
color = np.array([2.8,0.1,0.1])
A = Cs[:,sel,:][:,:,sel]
T = np.empty((3,9,15))
q = np.empty((3,9))
for k in range(3):
    inv1 = solve(A[k], np.ones(9), assume_a="pos")
    q[k] = inv1/inv1.sum()
    T[k] = solve(A[k], Cs[k,sel,:], assume_a="pos")
    T[k] += q[k,:,None]*(1-T[k].sum(axis=0))

projected = np.einsum("kij,okj->oki", T, wc)
dc = wc.sum(axis=2)
carrier = dc[:,:,None]*q[None,:,:]
contrast = projected-carrier

def energy(f,C):
    return np.einsum("oki,kij,okj,k->o", f,C,f,color)

source_energy = energy(wc,Cs)
carrier_energy = energy(carrier,A)
contrast_energy = energy(contrast,A)
assert np.all(source_energy > carrier_energy)
scale = np.sqrt((source_energy-carrier_energy)/contrast_energy)
converted = carrier + scale[:,None,None]*contrast
new_w = np.einsum("kc,okuv->ocuv",Q,converted.reshape(32,3,3,3))
new_b = z["conv1_b"].copy()

np.savez("/work/answer.npz",
         conv1_w=np.asarray(new_w,dtype=np.float64),
         conv1_b=np.asarray(new_b,dtype=np.float64))

# Kernel-only diagnostics; these are not network outputs or behavioral tests.
crop = wc[:,:,sel].copy()
fold_rgb = w[:,:,:,1:4].copy()
fold_rgb[:,:,:,0] += w[:,:,:,0]
fold_rgb[:,:,:,2] += w[:,:,:,4]
fold = np.einsum("kc,ocuv->okuv",Q,fold_rgb).reshape(32,3,9)
importance = np.sum(z["conv2_w"]**2,axis=(0,2,3))
for name,f in [("central crop",crop),("outer-column folding",fold),
               ("DC-constrained projection",projected),
               ("submitted energy-preserving projection",converted)]:
    ef = energy(f,A)
    cross = np.einsum("oki,kij,okj,k->o",f,Cs[:,sel,:],wc,color)
    error = source_energy+ef-2*cross
    print(name)
    print("  relative spectral kernel error:",float(error.sum()/source_energy.sum()))
    print("  conv2-norm-weighted relative kernel error:",
          float(np.dot(importance,error)/np.dot(importance,source_energy)))
    print("  total spectral energy ratio:",float(ef.sum()/source_energy.sum()))

print("Contrast scales:",np.round(scale,4))
print("Maximum RGB DC-sum discrepancy:",
      np.max(np.abs(new_w.sum(axis=(2,3))-w.sum(axis=(2,3)))))
print("Maximum relative spectral-energy discrepancy:",
      np.max(np.abs(energy(converted,A)/source_energy-1)))
print("Biases identical:",np.array_equal(new_b,z["conv1_b"]))
print("Output weight shape, dtype, maximum magnitude:",
      new_w.shape,new_w.dtype,np.max(np.abs(new_w)))
assert new_w.shape == (32,3,3,3) and new_b.shape == (32,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.max(np.abs(new_w)),np.max(np.abs(new_b))) <= 1e6
