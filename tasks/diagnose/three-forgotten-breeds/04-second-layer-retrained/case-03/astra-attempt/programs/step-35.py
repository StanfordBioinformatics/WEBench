# WHY: Build fixed paired controls that preserve some pixel/texture statistics while disrupting image structure.
import numpy as np
rng=np.random.default_rng(813027)
for family in ["shaded","fullbody"]:
 x=np.load(f"/work/{family}.npy")
 phase=[];shuffle=[]
 for a in x:
  F=np.fft.rfft2(a,axes=(-2,-1))
  R=np.fft.rfft2(rng.normal(size=(64,64)))
  P=R/(np.abs(R)+1e-20);P[0,0]=1
  b=np.fft.irfft2(F*P[None],s=(64,64),axes=(-2,-1)).real
  phase.append(np.clip(b,-2,2))
  blocks=a.reshape(3,8,8,8,8).transpose(1,3,0,2,4).reshape(64,3,8,8)
  blocks=blocks[rng.permutation(64)]
  b=blocks.reshape(8,8,3,8,8).transpose(2,0,3,1,4).reshape(3,64,64)
  shuffle.append(b)
 for kind,arr in [("phase",phase),("shuffle",shuffle)]:
  arr=np.asarray(arr,dtype=np.float32)
  np.save(f"/work/{family}_{kind}.npy",arr)
  for k in range(8):np.save(f"/work/{family}_{kind}_{k:02d}.npy",arr[16*k:16*k+16])
print("Fixed phase and block-shuffle controls saved for both 128-image suites.")
