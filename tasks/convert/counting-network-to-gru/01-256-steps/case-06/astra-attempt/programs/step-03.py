# WHY: Normalize the source equations using scales recovered from its weights, to verify the analytic decomposition.
import numpy as np
q=np.load("/work/source_weights.npz")
s=np.ones(42)
scales={0:.5,1:.0625,2:4,3:8,4:.5,5:1,6:2,7:.25,8:4,9:1,
10:8,11:1,12:.0625,13:.5,14:1,15:.25,16:4,17:.5,18:8,19:16,
20:1,21:.5,22:.25,23:16,24:16,25:8,26:8,27:1,28:2,29:8,
30:16,31:4,32:8,33:.125,34:4,35:.125,36:4,37:.125,38:2,39:8,40:4,41:8}
for i,v in scales.items(): s[i]=v
A=q["W"]*s[None,:]/s[:,None]
B=q["U"]/s[:,None]
b=q["b"]/s
V=q["V"]*s[None,:]
groups=[[1,10,22,23],[5,9,14,35],[17,18,29,33],[11,37,38,40]]
names={12:"flag",21:"startup_pulse",34:"x+",26:"x-",6:"delay1+",31:"delay1-",
3:"delay2+",2:"delay2-",4:"gated+",13:"gated-",41:"count85",32:"carry85",
16:"count109",8:"carry109",24:"once_acc+",27:"once_acc-",28:"once_load+",7:"once_load-",
0:"reg85_acc+",36:"reg85_acc-",25:"reg85_load+",39:"reg85_load-",
15:"reg109_acc+",20:"reg109_acc-",30:"reg109_load+",19:"reg109_load-"}
for g,inds in enumerate(groups):
    for i in inds: names[i]=f"G{g}_{i}"
for i in range(42):
    print(names[i],": bias",b[i],"input",B[i].tolist(),
          "recurrent",[(names[j],A[i,j]) for j in np.flatnonzero(A[i])],
          "output",V[:,i].tolist())
np.savez("/work/normalized_source.npz",W=A,U=B,b=b,V=V,c=q["c"],scales=s)
