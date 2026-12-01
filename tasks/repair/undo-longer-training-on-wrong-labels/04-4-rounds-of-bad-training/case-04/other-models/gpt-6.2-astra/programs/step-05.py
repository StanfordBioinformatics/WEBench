# WHY: Characterize nonuniform output-weight damage and how the remaining donor/recipient contrasts appear in fc1.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
A=W['fc1_w']; a=W['fc1_b']; B=W['fc2_w']; b=W['fc2_b']; C=np.argmax(W['mislabel_matrix'],axis=1)
print("B histogram bins of width .025")
print(np.round(np.arange(-.4,.176,.025),3))
print(np.stack([np.histogram(x,np.arange(-.40001,.19,.025))[0] for x in B]))
print("Class pair: B means in quartiles of B_donor - B_target, also A row mean/std")
for s,r in enumerate(C):
 if s==r: continue
 v=B[s]-B[r]
 print(s,r,np.stack([np.mean(x[np.array_split(np.argsort(v),4)],axis=1) for x in (B[s],B[r],A.mean(1),A.std(1))]))
print("stats B over bottom A std / A 85th percentile")
for x in [A.std(1),np.quantile(A,.85,axis=1)]:
 for ii in np.array_split(np.argsort(x),5):
  print(np.stack([B[:,ii].mean(1),B[:,ii].std(1)]))
