# WHY: Inspect symbolic pre-activations and their coefficient signs over the entire box.
import numpy as np
S=np.load("/work/symbolic.npz")
C=np.load("/work/certificate.npz")
P=np.load("/work/l2_alignment.npz")
for a,b,d in P["pairs"][:6]:
    a=int(a); b=int(b)
    ra=S["reps2"][a]; rb=S["reps2"][b]
    print("\nGROUPS",a,b)
    print("constant/x terms A",ra[:17].tolist())
    print("g1 positive",[(int(k),float(ra[17+k])) for k in range(180) if ra[17+k]>0])
    neg=[(int(k),float(ra[17+k])) for k in range(180) if ra[17+k]<0]
    print("g1 negative count",len(neg),"first",neg[:25])
    print("A-B",[(int(k),float(ra[k]-rb[k])) for k in np.flatnonzero(ra-rb)])
for l in (2,3):
    E=S["A_E"+str(l)]
    print("\nLayer",l,"x coefficient nonzeros",np.count_nonzero(E[:,1:17],axis=1).tolist()[:50])
    print("Bounds ratios",np.quantile(S["A_ub"+str(l)]/
        (1+np.abs(S["A_lb"+str(l)])),[0,.25,.5,.75,1]))
print("Layer-1 stable units:")
for n in ("A","B"):
    for i in np.flatnonzero(C[n+"_kind"][0]!=2):
        print(n,i,"kind",int(C[n+"_kind"][0,i]),
              "weights",W[n+"_W1"][i].tolist(),"bias",float(W[n+"_b1"][i]))
