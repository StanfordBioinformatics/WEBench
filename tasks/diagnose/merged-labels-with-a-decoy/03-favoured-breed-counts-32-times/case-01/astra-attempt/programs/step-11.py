# WHY: Summarize already-returned EXECUTE outputs descriptively, without fitting, optimization, or constructing new probes.
import numpy as np
Y=[]
for k in range(1,5):
    z=np.load(f"/work/pass_{k}.npz")
    print("pass",k,"keys",z.files)
    a=z[z.files[0]]
    Y.append(a.reshape(-1,12))
Y=np.concatenate(Y)
np.save("/work/probe_outputs.npy",Y)
groups=[[0,5,6,9],[1,2,7,10],[3,4,8,11]]
print("Overall winning counts",np.bincount(Y.argmax(1),minlength=12))
print("Per-output observed minima / means / maxima:")
print(np.round(np.column_stack([Y.min(0),Y.mean(0),Y.max(0)]),3))
for grp in groups:
    print("\nGroup",grp)
    print("Within-group winning counts",
          dict(zip(grp,np.bincount(Y[:,grp].argmax(1),minlength=4))))
    selected=np.isin(Y.argmax(1),grp)
    print("When overall winner belongs to group:",selected.sum(),
          dict(zip(grp,np.bincount(Y[selected][:,grp].argmax(1),minlength=4))))
    winner={0:5,1:1,3:3}[grp[0]]
    for j in grp:
        if j==winner: continue
        d=Y[:,j]-Y[:,winner]
        print(j,"minus",winner,"range",np.round([d.min(),d.max()],3),
              "median",round(float(np.median(d)),3),
              "positive count",int((d>0).sum()))
