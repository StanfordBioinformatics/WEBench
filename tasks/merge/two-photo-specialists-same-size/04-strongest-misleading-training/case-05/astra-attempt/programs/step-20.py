# WHY: Generate independent procedural probes for checking the already-fixed candidate, not for fitting.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(19017)
images=[]
for i in range(4):
    scene=np.zeros((3,64,64))
    for sig,amp in [(12,0.7),(4,0.45),(1.2,0.25),(0,0.12)]:
        q=rng.standard_normal((3,64,64))
        if sig:q=gaussian_filter(q,(0,sig,sig),mode="reflect")
        q=q/(q.std()+1e-12)
        scene+=amp*q
    yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
    edge=np.tanh((xx*np.cos(i)+yy*np.sin(i)-0.1)*12)
    scene+=rng.uniform(-.6,.6,(3,1,1))*edge
    scene+=np.array([-.4,.15,.6,-.1])[i]
    images.append(np.clip(scene,-2,1.984375))
np.save("/work/independent_probes.npy",np.asarray(images,dtype=np.float64))
print("Saved four independent procedural probes; answer.npz unchanged.")
