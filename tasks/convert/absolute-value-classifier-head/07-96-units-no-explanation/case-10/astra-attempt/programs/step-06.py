# WHY: Compare saved EXECUTE measurements only; no network is evaluated here.
import numpy as np
p1=np.load("/work/pass_1.npz")
p2=np.load("/work/pass_2.npz")
print("result keys:",p1.files,p2.files)
y=p1["source__outputs"]
yh=p2["base__outputs"]
err=np.sqrt(np.mean((yh-y)**2,axis=1))
N=2.4444730404703066
print("base n=16 relative RMS",np.sqrt(np.mean(err**2))/N,
      "max relative",err.max()/N,
      "class disagreements",np.sum(y.argmax(1)!=yh.argmax(1)))
z=p1["source__hidden"]
pos=[3,14,22,42,71,74,82,93,98,105,112,120]
neg=[16,38,67]
print("measured positive-unit minima:",dict(zip(pos,z[:,pos].min(axis=0))))
print("measured negative-unit maxima:",dict(zip(neg,z[:,neg].max(axis=0))))
print("per-vector relative errors:",err/N)
