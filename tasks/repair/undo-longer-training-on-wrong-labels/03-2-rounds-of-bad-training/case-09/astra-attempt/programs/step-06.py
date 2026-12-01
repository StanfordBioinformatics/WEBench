# WHY: Estimate output-row common offsets after projecting out first-layer weight subspaces.
import numpy as np
z=np.load("/work/head_original.npz"); A=z["A"]; B=z["B"]
a=A[:,:128]; b=B[:,:128]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
one=np.ones(128)
U=[0,1,3,6]; T=[4,8]; S=[2,5,7,9,10,11]
for centered in [False,True]:
 u,s,v=np.linalg.svd(a-a.mean(1,keepdims=True) if centered else a,full_matrices=False)
 print("A column-centered within rows:",centered)
 for r in [0,4,6,8,10,12,16,24,32]:
  d=one-u[:,:r]@(u[:,:r].T@one)
  offset=b@d/(d@one)
  print("rank",r,"remaining direction norm",np.linalg.norm(d),
        "offsets",offset,
        "role shifts",offset[U].mean()-offset[S].mean(),offset[U].mean()-offset[T].mean())
print("First-layer signal estimate from centered SVD")
u,s,v=np.linalg.svd(a-a.mean(1,keepdims=True),full_matrices=False)
print("Full singular spectrum",s)
# Estimate affine output offsets using each first-layer spectral cutoff, saved for inspection only.
offsets=[]
for r in range(33):
 d=one-u[:,:r]@(u[:,:r].T@one)
 offsets.append(b@d/(d@one))
np.save("/work/weight_subspace_offsets.npy",np.array(offsets))
