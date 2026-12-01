# WHY: Rank existing second-layer weight rows using output support and spatial weight statistics only.
import numpy as np
z=np.load("/work/source_weights.npz")
A,B,C=z["W1"],z["W2"],z["W3"]
D=(B@A).reshape(128,28,28)
regions=np.array([[a[3:14,3:14].mean(),a[3:14,14:25].mean(),
                   a[14:25,3:14].mean(),a[14:25,14:25].mean()] for a in D])
print("unit C5 C7 other_max | UL UR LL LR | bias")
for i in np.argsort(C[7])[::-1]:
    if C[7,i]>.025:
        print(i, np.round([C[5,i],C[7,i],np.max(C[[0,1,2,3,4,6,8],i])],3),
              np.round(regions[i],4),round(z["b2"][i],4))
print("\nWeight-map spatial summaries, class rows")
for c in [5,7]:
    a=(C[c]@B@A).reshape(28,28)
    print(c,np.round(a.reshape(7,4,7,4).mean((1,3)),3))
# Inspect signed maps for candidates with low upper-right weight.
ix=[i for i in range(128) if C[7,i]>.04]
ix=sorted(ix,key=lambda i:regions[i,1])
chars=" .:-=+*#%@"
for i in ix[:8]:
    a=D[i].reshape(14,2,14,2).mean((1,3))
    q=np.quantile(np.abs(a),.95)+1e-12
    print("\nrow",i,"POSITIVE | NEGATIVE")
    for r in a:
        print("".join(chars[int(np.clip(v/q*9,0,9))] for v in r)+" | "+
              "".join(chars[int(np.clip(-v/q*9,0,9))] for v in r))
np.save("/work/row_regions.npy",regions)
