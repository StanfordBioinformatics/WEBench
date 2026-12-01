# WHY: Compare proportionality in inactive-unit weight columns to distinguish checkpoint chronology using weights only.
import numpy as np
D=np.load("/work/heads.npz")
A,B,DA,DB=[D[k] for k in ["A","B","DAs","DBs"]]
R=np.load("/work/reference.npz")["B"]
np.set_printoptions(precision=10,suppress=True,linewidth=160)
records=[]
for k in range(128):
    r=R[:,k]; b=B[:,k]
    c=np.dot(r,b)/np.dot(r,r)
    residual=np.linalg.norm(b-c*r)
    records.append((residual,c,k,np.linalg.norm(b-r),np.linalg.norm(r)))
print("Most nearly proportional source/checkpoint columns")
for rec in sorted(records)[:20]:
    print(rec)
print("Previously unchanged fc1 rows:")
for k in [2,46,99,101,126]:
    print(k,"source/ref ratios",B[:,k]/R[:,k],
          "ref norm",np.linalg.norm(R[:,k]),"delta norm",np.linalg.norm(B[:,k]-R[:,k]))
print("Nominal 392-step decay factors", (1-1e-3*5e-4)**392,
      float(np.float32(1-1e-3*5e-4))**392)
print("Family fc2 edit column norms at these units",
      np.linalg.norm(DB[6][:,[2,46,99,101,126]],axis=0))
print("Alternative family fc2 edit column norms at these units",
      np.linalg.norm(DB[3][:,[2,46,99,101,126]],axis=0))
