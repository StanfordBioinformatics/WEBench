# WHY: Algebraically normalize the source weights to expose its hand-built mechanism.
import numpy as np, json
a=np.load("/work/source_weights.npz")
s=np.zeros(48)
groups={
"A":[11,17,40,45],
"B":[4,8,22,23,25,31],
"C":[12,35,39],
"D":[16,29,46]}
for ids in groups.values():
    for i in ids:
        s[i]=2*abs(a["U"][i,0])
scales={0:16,1:1/16,2:8,3:8,5:8,6:8,7:16,9:4,10:1/2,
13:8,14:1,15:1/8,18:1/2,19:1/4,20:2,21:4,24:4,26:16,27:4,28:1,
30:16,32:1,33:1/8,34:8,36:1/2,37:1/8,38:1/16,41:1/4,42:8,43:1/2,44:2,47:2}
for i,v in scales.items(): s[i]=v
assert np.all(s>0)
wn=a["W"]*s[None,:]/s[:,None]
un=a["U"]/s[:,None]
bn=a["b"]/s
vn=a["V"]*s
for i in range(48):
    print(i, "W",[(int(j),float(wn[i,j])) for j in np.flatnonzero(wn[i])],
          "U",un[i].tolist(),"b",bn[i],"V",vn[:,i].tolist())
np.savez("/work/normalized.npz", W=wn,U=un,b=bn,V=vn,c=a["c"],scales=s)
with open("/work/groups.json","w") as f: json.dump(groups,f)
