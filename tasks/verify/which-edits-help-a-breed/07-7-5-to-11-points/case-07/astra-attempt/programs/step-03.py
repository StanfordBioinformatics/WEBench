# WHY: Analyze head geometry, provably inactive ReLUs, and weight alignments only.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
cs=[3,9,19,8,13,14,17,12,15,1]
dead=(A.max(axis=1)<=0)&(b<=0)
print("fc1 ranges", A.min(),A.max(),"bias",b.min(),b.max())
print("provably dead",np.where(dead)[0])
print("fc1 bias",np.round(b,4))
print("fc1 positive counts",np.sum(A>0,axis=1))
print("fc1 row sums",np.round(A.sum(axis=1),3))
print("fc1 row norms",np.round(np.linalg.norm(A,axis=1),3))
print("conv6 bias",np.round(W["conv6_b"],3))
dirs={
 "one":np.ones(128),
 "bpos":np.maximum(b,0),
 "Anorm":np.linalg.norm(A,axis=1),
 "Apossum":np.maximum(A,0).sum(axis=1),
 "Asumpos":np.maximum(A.sum(axis=1),0),
 "Fpossum":np.maximum(F,0).sum(axis=0),
 "Fnorm":np.linalg.norm(F,axis=0),
}
R=[]
for j,c in enumerate(cs):
 D=np.asarray(W[f"edit{j}_dw"])
 rows=np.where(np.linalg.norm(D,axis=1)>0)[0]
 for r in rows:
  v=D[r]; R.append(v/np.linalg.norm(v))
  ix=np.argsort(np.abs(v))[-12:][::-1]
  print("\nedit",j,"row",r,"largest",list(zip(ix,np.round(v[ix],4))))
  print("dead norm fraction",np.linalg.norm(v[dead])/np.linalg.norm(v))
  print("alignments",{k:round(float(v@d/(np.linalg.norm(v)*np.linalg.norm(d)+1e-30)),4) for k,d in dirs.items()})
  print("F cos",np.round(F@v/(np.linalg.norm(F,axis=1)*np.linalg.norm(v)),3))
print("\nedit row cosines",np.round(np.array(R)@np.array(R).T,2))
