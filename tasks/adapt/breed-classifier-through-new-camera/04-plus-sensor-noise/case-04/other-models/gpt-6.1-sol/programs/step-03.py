# WHY: Analyze first-layer weight statistics and the camera transfer function, without evaluating a network.
import numpy as np
z=np.load("/work/source_weights.npz")
w=z["conv1_w"]; b=z["conv1_b"]
s=w.sum((2,3))
print("camera A:", z["cam_gain"][0]*z["cam_mix"])
print("camera A singular values:",np.linalg.svd(z["cam_gain"][0]*z["cam_mix"])[1])
print("filter channel DC / norm / bias")
for i in range(32):
    print(i, np.round(s[i],3),round(np.linalg.norm(w[i]),3),round(b[i],3))
design=np.column_stack([np.ones(32),s])
coef=np.linalg.lstsq(design,b,rcond=None)[0]
print("bias = constant + DC @ coefficients:",coef)
print("residual rms:", np.sqrt(np.mean((b-design@coef)**2)))
for a in [0,np.pi/8,np.pi/4,3*np.pi/8,np.pi/2,3*np.pi/4,np.pi]:
    transfer=np.sum(z["cam_blur"]*np.cos(a*np.arange(-5,6)))
    print("blur at frequency", a/np.pi, "pi:",transfer)
print("noise stdev at midgrey, standardized:",4*np.sqrt(z["cam_noise"][0]**2+.5*z["cam_noise"][1]**2))
print("filter norms",np.linalg.norm(w.reshape(32,-1),axis=1))
