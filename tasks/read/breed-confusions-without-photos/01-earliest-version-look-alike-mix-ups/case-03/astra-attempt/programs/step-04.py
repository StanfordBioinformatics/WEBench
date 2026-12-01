# WHY: Summarize first-layer filter frequency structure and reverse weight
# directions, including inhibition. All quantities are derived from weights.
import numpy as np
w=np.load("/work/weights.npz")
mats=[]
for l in range(1,7):
    a=w[f"conv{l}_w"].sum((2,3))
    if l==4:
        z=np.zeros((96,96))
        for g in range(4): z[24*g:24*(g+1),24*g:24*(g+1)]=a[24*g:24*(g+1)]
        a=z+np.eye(96)
    mats.append(a)
d=w["fc2_w"]-w["fc2_w"].mean(0)
d=np.maximum(d,0)@w["fc1_w"]
for l in range(6,1,-1):
    d=np.maximum(d,0)@mats[l-1]
print("Signed guided directions at first-layer channels: rows channels, columns units")
for k in range(32):
    print(k,np.round(d[:,k],3))
np.save("/work/guided_signed_c1.npy",d)
c=w["conv1_w"]
print("conv1 luminance filters (sum RGB)")
for k in range(32):
    z=c[k].sum(0)
    frac=np.linalg.norm(z)**2/(3*np.linalg.norm(c[k])**2)
    print(k,"luminance fraction",round(float(frac),3),"\n",np.round(z,2))
print("Signed color contrasts before first-layer clipping")
for p,q in [(0,3),(1,5),(2,4),(6,7)]:
    v=d[p]-d[q]
    print((p,q),"RGB",np.round(v@mats[0],3),
          "blue filters",np.round(v[[4,22]],3),
          "warm filters",np.round(v[[5,9,10,11,15,24,29]],3),
          "brightness filters",np.round(v[[6,20,23,25]],3))
