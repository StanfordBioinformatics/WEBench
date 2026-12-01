# WHY: Measure EXECUTE pass 2 and generate domain-corner inputs without evaluating either network.
import numpy as np
a=np.load("/work/pass_2.npz")
e=np.abs(a["answer__outputs"]-a["source__outputs"])
print("Pass 2 maximum error:",e.max())
print("Maxima per output:",e.max(axis=(0,1)))
print("Steps above 1e-4:",np.count_nonzero(np.any(e>1e-4,axis=2)))
corners=np.array([(s0,s1,v) for s0 in [-1.,1.] for s1 in [-1.,1.]
                  for v in [-1.,1.]],dtype=np.float64)
x=np.broadcast_to(corners[:,None,:],(8,4096,3)).copy()
np.save("/work/corners.npy",x)
