# WHY: Form regularized pseudoinverses of weight matrices and inspect the resulting weight-derived early-filter coefficients.
import numpy as np
w=np.load("/work/original.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
mats=[]
for l in range(2,7):
    m=w[f"conv{l}_w"].sum((2,3))
    if l==4:
        mm=np.eye(96)
        for g in range(4): mm[g*24:(g+1)*24,g*24:(g+1)*24]+=m[g*24:(g+1)*24]
        m=mm
    mats.append(m)
mats.append(w["fc1_w"])
a=w["fc2_w"]-w["fc2_w"].mean(0)
c1=w["conv1_w"]
sums=c1.sum((2,3))
gray=c1.mean(1)
energy=np.linalg.norm(gray.reshape(32,-1),axis=1)
results={}
for reg in [.03,.1,.3,1.,3.]:
    for clipping in [False,True]:
        d=a.copy()
        for m in mats[::-1]:
            if clipping:
                d=np.maximum(d,0)
            U,s,Vt=np.linalg.svd(m,full_matrices=False)
            ridge=reg*np.median(s)
            p=(U*(s/(s*s+ridge*ridge)))@Vt
            d=d@p
            d=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-9)
        if clipping:d=np.maximum(d,0)
        d=d-d.mean(0)
        d=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-9)
        results[f"{reg}_{clipping}"]=d
        # Contrast pairs for brightness, blue/yellow, green/magenta, and spatial detail.
        attr=np.stack([d[:,[0,22,30]].sum(1)-d[:,[15,16,23]].sum(1),
                       d[:,19]-d[:,[7,31]].sum(1),
                       d[:,[3,10,28]].sum(1)-d[:,[4,9]].sum(1),
                       d@energy],1)
        print("ridge",reg,"positive truncation",clipping,
              "\ncolumns: brightness, blue-minus-yellow, green-minus-red, detail\n",attr)
np.savez("/work/inverse_channel_directions.npz",**results)
