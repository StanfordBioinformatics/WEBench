# WHY: Compare class-specific weight connectivity without evaluating any input.
import numpy as np
from scipy.fft import dctn
z=np.load("/work/weights.npz")
K={i:z[f"conv{i}_w"].sum((2,3)) for i in range(1,7)}
Q=np.zeros((96,96))
for g in range(4): Q[g*24:g*24+24,g*24:g*24+24]=K[4][g*24:g*24+24]
K[4]=Q
F=z["fc2_w"]-z["fc2_w"].mean(0)
A=z["conv2_w"].reshape(64,-1)
U,S,V=np.linalg.svd(A,full_matrices=False)
B=dctn(z["conv2_w"],axes=(2,3),norm="ortho")
features={
"bias":z["conv2_b"],
"mean":A.mean(1),
"norm":np.linalg.norm(A,axis=1),
"dc":np.linalg.norm(B[:,:,0,0],axis=1),
"hf":np.linalg.norm(B[:,:,2:,:].reshape(64,-1),axis=1),
}
dirs={}
for mode in ["linear","centered","support","support_norm"]:
    d=F.copy()
    for w in [z["fc1_w"],K[6],K[5],np.eye(96)+.5*K[4],K[3]]:
        if mode.startswith("support"): d=np.maximum(d,0)
        if mode=="support_norm": w=w/(np.linalg.norm(w,axis=1,keepdims=True)+1e-12)
        d=d@w
        if mode=="centered": d-=d.mean(1,keepdims=True)
    dirs[mode]=d
    print("\nMODE",mode)
    print("j   bias/mean/norm/DC/HF feature-cosines    overall/DC/HF projected gains")
    for j in range(16):
        p=d[j]-d.mean(0) if mode.startswith("support") else d[j]
        p=p/(np.linalg.norm(p)+1e-12)
        sc=[p@(v-v.mean())/(np.linalg.norm(v-v.mean())+1e-12) for v in features.values()]
        gains=[np.linalg.norm(p@a)/np.sqrt(np.mean(np.sum(a*a,axis=1))) for a in [A,B[:,:,0,0],B[:,:,2:,:].reshape(64,-1)]]
        print(j,np.round(sc,3),np.round(gains,3))
np.savez("/work/path_analysis.npz",**dirs,U=U,S=S,V=V,**features)
