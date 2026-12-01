# WHY: Compare several predeclared weight-only backprojection conventions, including scale-normalised kernels and positive feature support.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
D=np.load("/work/weight_summary.npz")
F=D["F"]; A=D["A"]; rgb=D["rgb"]; n=D["norm"]
Ms=[A]+[D[f"K{i}"] for i in [6,5,4,3,2]]
allres={}
for normalize in [False,True]:
    matrices=[]
    for idx,M in enumerate(Ms):
        if not normalize: matrices.append(M)
        else:
            if idx==0: scales=np.linalg.norm(W["fc1_w"],axis=1)
            else:
                i=[6,5,4,3,2][idx-1]
                scales=np.linalg.norm(np.asarray(W[f"conv{i}_w"]).reshape(M.shape[0],-1),axis=1)
                if i==4: scales=np.sqrt(1+scales**2)
            matrices.append(M/(scales[:,None]+1e-12))
    for start in ["centered","positive","raw-positive"]:
        for recenter in [False,True]:
            R=F.copy() if start!="raw-positive" else np.asarray(W["fc2_w"]).copy()
            for idx,M in enumerate(matrices):
                if start!="centered" or idx>0:
                    R=np.maximum(R,0)
                R=R@M
                if recenter: R=R-R.mean(0)
            R=np.maximum(R,0)
            # Convert backward channel associations to first-layer kernel combinations.
            C=R@rgb
            C=C/(np.linalg.norm(R*n,axis=1,keepdims=True)+1e-12)
            label=f"norm={normalize},start={start},center={recenter}"
            allres[label]=R
            print(label)
            print("unit [R,G,B, R-B, brightness]:")
            print(np.round(np.column_stack([C,C[:,0]-C[:,2],C.sum(1)]),3))
np.savez("/work/positive_support.npz",**{str(k):v for k,v in enumerate(allres.values())})
