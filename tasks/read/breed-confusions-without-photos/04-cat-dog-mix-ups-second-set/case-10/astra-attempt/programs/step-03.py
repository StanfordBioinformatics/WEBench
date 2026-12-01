# WHY: Trace output weight directions to early filters and summarize those filters' color/spatial structure.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.asarray(W["fc2_w"]); A=A-A.mean(axis=0)
B=A@W["fc1_w"]
M={}
for i in range(1,7):
    w=np.asarray(W[f"conv{i}_w"])
    t=w.sum(axis=(2,3))
    if i==4:
        full=np.zeros((96,96))
        for g in range(4): full[g*24:(g+1)*24,g*24:(g+1)*24]=t[g*24:(g+1)*24]
        t=np.eye(96)+full
    M[i]=t
D=B.copy()
dirs={6:D.copy()}
for i in range(6,1,-1):
    D=D@M[i]
    dirs[i-1]=D.copy()
w1=np.asarray(W["conv1_w"])
print("conv1: index, bias, norm, RGB sums, DC/total energy")
for i in range(32):
    t=w1[i]; dc=t.sum(axis=(1,2))
    print(i, round(float(W["conv1_b"][i]),3), round(np.linalg.norm(t),3),np.round(dc,3),
          round(np.sum(dc**2)/15/np.sum(t*t),3))
print("\nlinear-path RGB sums (NOT network responses):")
print(D@M[1])
print("linear-path conv1 directions:")
print(D)
print("\nNormalized conv1-filter coefficient ranking per output")
for j in range(8):
    z=D[j]*np.linalg.norm(w1.reshape(32,-1),axis=1)
    ix=np.argsort(z)
    print(j,"positive",list(zip(ix[-8:][::-1].tolist(),np.round(z[ix[-8:][::-1]],3))),
          "negative",list(zip(ix[:5].tolist(),np.round(z[ix[:5]],3))))
for i in [2,3,4,5,6]:
    d=dirs[i]
    z=d@np.asarray(W[f"conv{i}_b"])
    print("bias projection layer",i,np.round(z,3))
np.savez("/work/path_directions.npz",**{f"d{k}":v for k,v in dirs.items()})
