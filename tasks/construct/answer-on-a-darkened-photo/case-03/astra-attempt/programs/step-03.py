# WHY: Examine affine-filter geometry and head signs; all quantities are functions of weights alone.
import numpy as np
z=np.load("/work/source_weights.npz")
for n in ["conv1","conv2","conv3","conv4","conv5","conv6","fc1"]:
    w=z[n+"_w"]; b=z[n+"_b"]
    a=w.reshape(len(w),-1); s=a.sum(1); norm=np.linalg.norm(a,axis=1)
    print(n,"sum quantiles",np.round(np.quantile(s,[0,.1,.25,.5,.75,.9,1]),3),
          "positive counts",np.round(np.quantile((a>0).mean(1),[0,.25,.5,.75,1]),3),
          "sum/b correlation",round(float(np.corrcoef(s,b)[0,1]),3))
print("fc1 row sum:",np.round(z["fc1_w"].sum(1),2))
print("fc2 column norms:",np.round(np.linalg.norm(z["fc2_w"]-z["fc2_w"].mean(0),axis=0),2))
for i in range(32):
    a=z["conv1_w"][i]; lum=a.sum(0)/np.sqrt(3)
    print("c1",i,"norm",round(float(np.linalg.norm(a)),2),
          "luminance fraction",round(float(np.sum(lum*lum)/np.sum(a*a)),2),
          "luminance filter",np.round(lum,2).tolist())
