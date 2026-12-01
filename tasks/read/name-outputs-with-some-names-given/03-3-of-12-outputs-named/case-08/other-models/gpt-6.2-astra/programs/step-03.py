# WHY: Compare weight-only class directions across layers, and look at the RGB ends of the paths.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=150)
def cen(d):return d-d.mean(0,keepdims=True)
def unit(d):return d/(np.linalg.norm(d,axis=-1,keepdims=True)+1e-12)
def mat(i):
 m=W[f"conv{i}_w"].sum((2,3))
 if i==4:
  m=np.eye(96)
  for g in range(4):
   s=slice(24*g,24*g+24)
   m[s,s]+=W["conv4_w"][s].sum((2,3))
 return m
for mode in ["linear","positive","contrast-positive"]:
 print(mode)
 d=cen(W["fc2_w"])
 for name,m in [("fc1",W["fc1_w"])]+[(f"conv{i}",mat(i)) for i in range(6,0,-1)]:
  if mode!="linear": d=np.maximum(d,0)
  d=d@m
  if mode=="contrast-positive": d=cen(d)
  if name in ("conv5","conv3","conv2"):
   r=unit(cen(d))@unit(cen(d)).T
   print(name,np.array([np.argsort(-q)[1:4] for q in r]).T)
 print("RGB DC",unit(cen(d)))
