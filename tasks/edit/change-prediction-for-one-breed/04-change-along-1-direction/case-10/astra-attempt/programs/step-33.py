# WHY: Compare outputs already returned by EXECUTE and record empirical checks; do not evaluate or modify a network.
import numpy as np
O=np.load("/work/original_measurements.npz")
P=[np.load(f"/work/pass_{i}.npz") for i in (25,26,27)]
L=np.concatenate([p["answer__outputs"] for p in P])
H=np.concatenate([p["answer__hidden"] for p in P])
p0=O["L"].argmax(axis=1);p1=L.argmax(axis=1)
print("Target predictions: source",p0[:4],"edited",p1[:4])
eligible=(p0[:4]==0)
print("Eligible target success",int(np.sum(p1[:4][eligible]==3)),"/",int(eligible.sum()))
print("All target examples assigned destination",int(np.sum(p1[:4]==3)),"/ 4")
print("Close retention",int(np.sum(p0[4:12]==p1[4:12])),"/ 8")
print("Unrelated retention",int(np.sum(p0[12:]==p1[12:])),"/ 24")
print("Changed original indices",np.flatnonzero(p0!=p1))
br=np.load("/work/breeds.npz")
breeds=np.r_[np.ones(4,dtype=int),br["close"].astype(int),br["unrelated"].astype(int)]
for i in np.flatnonzero(p0!=p1):
    print("change",int(i),"breed",int(breeds[i]),"source",int(p0[i]),"edited",int(p1[i]))
j=int(np.load("/work/design.npz")["neuron"])
print("Replaced unit source activations: mean/max",O["H"][:,j].mean(),O["H"][:,j].max())
print("Maximum hidden difference outside edited unit",
      np.max(np.abs(np.delete(H-O["H"],j,axis=1))))
np.savez("/work/original_check.npz",p0=p0,p1=p1)
