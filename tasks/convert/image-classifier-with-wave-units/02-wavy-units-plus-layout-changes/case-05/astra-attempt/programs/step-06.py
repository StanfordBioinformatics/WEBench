# WHY: Construct the target by analytic Fourier replacement, exact pooling fusion, and exact anchored-readout cancellation.
import numpy as np
S = np.load("/work/source_arrays.npz")
P = np.load("/work/pass_1.npz")
F = np.load("/work/fourier_design.npz")
observed = []
for layer in (1,2):
    lo = P[f"source__preactivation_minimum_pre{layer}"].min(0)
    hi = P[f"source__preactivation_maximum_pre{layer}"].max(0)
    observed.append(np.maximum(S[f"probe_abs_pre{layer}"], np.maximum(-lo,hi)))
n = np.arange(1,16,2,dtype=float)
base_c = 4/(np.pi**2*n*n)
tail_bound = 2/np.pi**2 * (np.pi**2/8 - np.sum(1/n**2))
scalar_bound = tail_bound + .5*np.abs(F["c"]-base_c).sum()
R1 = 1.2*observed[0]
propagated_error = np.abs(S["source_w2"]).sum((2,3)) @ (scalar_bound*R1)
R2 = 1.2*observed[1]+propagated_error

T = dict(w1=S["source_w1"].copy(), b1=S["source_b1"].copy(),
         w2=np.repeat(np.repeat(S["source_w2"],2,axis=2),2,axis=3)/4,
         b2=S["source_b2"].copy())
for i,R in [(1,R1),(2,R2)]:
    T[f"a{i}"] = F["a"][None,:]/R[:,None]
    T[f"t{i}"] = np.zeros((len(R),8))
    T[f"c{i}"] = R[:,None]*F["c"][None,:]
    T[f"d{i}"] = R*F["d"]

# Whole-domain absolute bounds using phi(u)=u+sin(u)^2 and zero phases.
Z1 = np.abs(T["w1"]).sum((1,2,3))+np.abs(T["b1"])
H1 = np.abs((T["a1"]*T["c1"]).sum(1))*Z1 + np.abs(T["c1"]).sum(1) + np.abs(T["d1"])
Z2 = np.abs(T["w2"]).sum((2,3))@H1+np.abs(T["b2"])
H2 = np.abs((T["a2"]*T["c2"]).sum(1))*Z2 + np.abs(T["c2"]).sum(1) + np.abs(T["d2"])
T["anchor"] = H2+1.
T["head"] = np.concatenate([S["source_head"],-S["source_head"]],axis=0)
T["bias"] = S["source_bias"]+(80/81)*(T["anchor"]@S["source_head"])
T = {k: np.asarray(v,dtype=np.float64) for k,v in T.items()}
np.savez("/work/answer.npz",**T)
np.savez("/work/construction_metadata.npz",R1=R1,R2=R2,
         scalar_bound=scalar_bound, propagated_error=propagated_error,
         Z1=Z1,H1=H1,Z2=Z2,H2=H2)
print("R1:",R1)
print("R2:",R2)
print("scalar relative error bound:", scalar_bound)
print("anchor:", T["anchor"])
print("parameter count:",sum(v.size for v in T.values()))
print("saved /work/answer.npz")
