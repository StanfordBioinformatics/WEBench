# WHY: Solve first-layer bias-cancellation equations directly from weights; no images are generated or evaluated.
import numpy as np
w=np.load("/work/source_weights.npz")
out={}
for p in ["t1_conv1","t2_b1"]:
    A=w[p+"_w"].sum((2,3));b=w[p+"_b"]
    m=np.linalg.lstsq(A,-b,rcond=None)[0]
    out[p+"_input_center"]=m
    print(p,"RGB gauge",m,
          "bias RMS",np.sqrt(np.mean(b*b)),
          "remaining affine coefficient RMS",np.sqrt(np.mean((b+A@m)**2)))
np.savez("/work/input_centers.npz",**out)
