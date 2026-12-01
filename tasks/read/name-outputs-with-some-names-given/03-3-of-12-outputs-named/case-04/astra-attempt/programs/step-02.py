# WHY: Compute weight-only class directions and low-level filter descriptors.
import numpy as np
w=np.load("/work/weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
m={}
for i in [1,2,3,5,6]:
    m[i]=w[f"conv{i}_w"].sum(axis=(2,3))
m[4]=np.zeros((96,96))
for g in range(4):
    m[4][24*g:24*g+24,24*g:24*g+24]=w["conv4_w"][24*g:24*g+24].sum((2,3))
f=w["fc2_w"]-w["fc2_w"].mean(0)
p=f @ w["fc1_w"]
print("fc1-backprojected direction correlation:\n",np.corrcoef(p))
print("Conv1 filter DC, bias, residual energy, h/v edge energy")
c=w["conv1_w"]
dc=c.sum((2,3))
res=c-c.mean((2,3),keepdims=True)
for k in range(32):
    horiz=np.linalg.norm(np.diff(c[k],axis=2))
    vert=np.linalg.norm(np.diff(c[k],axis=1))
    print(k, "DC",dc[k].round(3),"bias",round(w["conv1_b"][k],3),
          "detail",round(np.linalg.norm(res[k]),3),"hv",round(horiz/(vert+1e-10),3))
saved={"dc":dc, "p":p}
for norm in [False,True]:
    mats={k:(v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8) if norm else v) for k,v in m.items()}
    for mode in ["linear","positive","positive_start"]:
        d=f.copy()
        if mode!="linear": d=np.maximum(d,0)
        d=d@w["fc1_w"]
        if mode=="positive": d=np.maximum(d,0)
        for i in [6,5,4,3,2]:
            if i==4: d=d+d@mats[i]
            else: d=d@mats[i]
            if mode=="positive": d=np.maximum(d,0)
        saved[f"d_{norm}_{mode}"]=d
        d=d/(np.linalg.norm(d,axis=1,keepdims=True)+1e-10)
        print("\nMode",norm,mode,"RGB backprojection:\n",d@dc)
        print("top conv1 channels", np.argsort(d,axis=1)[:,-6:][:,::-1])
np.savez("/work/directions.npz",**saved)
