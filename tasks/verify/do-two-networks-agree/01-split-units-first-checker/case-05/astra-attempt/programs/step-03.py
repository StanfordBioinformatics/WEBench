# WHY: Analyze symbolic coefficient differences and first-layer box geometry, without evaluating inputs.
import numpy as np
D = np.load("/work/weights_copy.npz")
S = np.load("/work/algebra.npz")
C = np.load("/work/answer.npz")
G1 = S["groups1"]
print("FIRST-LAYER GROUP GEOMETRY")
norm = np.abs(G1[:,:16]).sum(axis=1)
bias = G1[:,-1]
ratio = bias / norm
for k in np.argsort(ratio)[:25]:
    print("group",int(k),"bias/L1",float(ratio[k]),"row",G1[k,:16].tolist(),
          "bias",float(bias[k]),
          "units",[(N,np.flatnonzero(C[N.lower()+"_group"][0]==k).tolist()) for N in "AB"])
print("positive bias ratios",np.sort(ratio)[-12:])

G2 = S["groups2"]
ka = np.unique(C["a_group"][1].astype(int))
kb = np.unique(C["b_group"][1].astype(int))
onlya = np.setdiff1d(ka,kb)
onlyb = np.setdiff1d(kb,ka)
print("layer2 unique A,B,unmatched:",len(ka),len(kb),len(onlya),len(onlyb))
AA,BB = G2[onlya],G2[onlyb]
cos = (AA@BB.T)/np.linalg.norm(AA,axis=1)[:,None]/np.linalg.norm(BB,axis=1)[None,:]
nearest = np.argmax(cos,axis=1)
changed_counts = np.zeros(G2.shape[1],dtype=int)
pairs = []
for t,j in enumerate(nearest):
    a,b = int(onlya[t]),int(onlyb[j])
    va,vb = G2[a],G2[b]
    # Determine a robust proportional factor from the ratios of nonzero coefficients.
    mask = (va != 0)&(vb != 0)
    rr = vb[mask]/va[mask]
    values,counts = np.unique(rr,return_counts=True)
    factor = values[np.argmax(counts)]
    diff = vb-factor*va
    nz = np.flatnonzero(np.abs(diff)>1e-10)
    changed_counts[nz] += 1
    pairs.append((a,b,float(factor),nz,diff[nz]))
for a,b,f,nz,dv in pairs[:30]:
    print("pair",a,b,"factor",f,"cos",float(cos[list(onlya).index(a),list(onlyb).index(b)]),
          "diff",list(zip(nz.tolist(),dv.tolist()))[:25],"ndiff",len(nz))
print("most frequent changed columns:",
      [(int(i),int(changed_counts[i])) for i in np.argsort(-changed_counts)[:30]])
np.savez("/work/pair_analysis.npz", onlya=onlya,onlyb=onlyb,cos=cos,nearest=nearest)
