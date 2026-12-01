# WHY: Compare predefined weight-only backprojection formulas for RGB and
# first-layer filter associations. No input is supplied or evaluated.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
fc2=np.asarray(W["fc2_w"])
fc1=np.asarray(W["fc1_w"])
mats={}
for k in [2,3,5,6]:
    mats[k]=np.asarray(W[f"conv{k}_w"]).sum((2,3))
mats[4]=np.eye(96)
for g in range(4):
    mats[4][g*24:(g+1)*24,g*24:(g+1)*24]+=W["conv4_w"][g*24:(g+1)*24].sum((2,3))
c1=np.asarray(W["conv1_w"])
rgb=c1.sum((2,3))
# Orthogonal RGB axes: brightness, red-vs-blue warmth, green-vs-magenta.
axes=np.array([[1,1,1],[1,0,-1],[-.5,1,-.5]]).T
axes/=np.linalg.norm(axes,axis=0)
result={}
for start in ["raw","centered","positive"]:
    p0={"raw":fc2,"centered":fc2-fc2.mean(0),"positive":np.maximum(fc2,0)}[start]
    for norm in [False,True]:
        for rectify in [False,True]:
            p=p0.copy()
            for mat in [fc1,mats[6],mats[5],mats[4],mats[3],mats[2]]:
                if norm: mat=mat/np.maximum(np.linalg.norm(mat,axis=1,keepdims=True),1e-12)
                p=p@mat
                if rectify: p=np.maximum(p,0)
            key=f"{start}_norm{int(norm)}_rect{int(rectify)}"
            result[key]=p
            p=p-p.mean(0)
            col=p@rgb@axes
            col/=np.maximum(np.sqrt((col**2).mean(0)),1e-12)
            print(key, "columns brightness/warmth/green:\n",col)
            if rectify:
                z=p/np.maximum(p.std(0),1e-12)
                print("Top contrasting filters:",[np.argsort(z[u])[-5:][::-1].tolist() for u in range(12)])
np.savez("/work/algebraic_signatures.npz",**result)
