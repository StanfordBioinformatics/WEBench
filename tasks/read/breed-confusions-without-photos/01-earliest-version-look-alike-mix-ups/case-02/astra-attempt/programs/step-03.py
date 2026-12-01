# WHY: Test robustness of semantic weight alignments under stated algebraic
# projections: transpose products, regularized inverses, and positive directions.
import numpy as np
w=np.load("/work/weights.npz")
z=np.load("/work/alignment_base.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=150)
C=w["conv1_w"]; rgb=z["rgb"]; tex=z["texture"]
pairs=[(0,6),(3,5),(1,4),(2,7)]
H=w["fc2_w"]@w["fc1_w"]
M={k:z[f"M{k}"] for k in [2,3,4,5,6]}
# Filter descriptors are computed solely from conv1 weights.
lum=C.mean(1)
lumtex=np.linalg.norm((lum-lum.mean((1,2),keepdims=True)).reshape(32,-1),axis=1)
color=np.linalg.norm(rgb-rgb.mean(1,keepdims=True),axis=1)
desc=np.column_stack([tex,lumtex,rgb.sum(1),rgb[:,0]-rgb[:,2],
                      rgb[:,1]-(rgb[:,0]+rgb[:,2])/2,color])
desc=(desc-desc.mean(0))/(desc.std(0)+1e-10)
print("Descriptor columns: texture, luminance texture, brightness, warm, green, chromaticity")
saved={}
for scale in ["raw","row_norm"]:
  for kind in ["transpose","ridge_1","ridge_0.2"]:
    mats={}
    F=w["fc1_w"].copy()
    allm={1:F,**M}
    for k,A0 in allm.items():
      A=A0.copy()
      if scale=="row_norm": A/=np.linalg.norm(A,axis=1,keepdims=True)+1e-12
      if kind=="transpose": mats[k]=A
      else:
        reg=float(kind.split("_")[1])*np.linalg.norm(A,2)**2
        mats[k]=np.linalg.solve(A@A.T+reg*np.eye(A.shape[0]),A)
    for gate in ["signed","class_positive","pair_positive"]:
      D=w["fc2_w"].copy()
      if gate=="class_positive": D=np.maximum(D-D.mean(0),0)
      if gate=="pair_positive":
        D=np.array([w["fc2_w"][a]-w["fc2_w"][b] for a,b in pairs]+
                   [w["fc2_w"][b]-w["fc2_w"][a] for a,b in pairs])
        D=np.maximum(D,0)
      for k in [1,6,5,4,3,2]:
        D=D@mats[k]
        if gate=="class_positive": D=np.maximum(D-D.mean(0),0)
        elif gate=="pair_positive": D=np.maximum(D,0)
        else: D-=D.mean(1,keepdims=True)
        D/=np.linalg.norm(D,axis=1,keepdims=True)+1e-12
      if gate=="pair_positive": dif=D[:4]-D[4:]
      else: dif=np.array([D[a]-D[b] for a,b in pairs])
      dif/=np.linalg.norm(dif,axis=1,keepdims=True)+1e-12
      key=scale+"_"+kind+"_"+gate
      saved[key]=dif
      print("\n",key,"\npairs 0-6, 3-5, 1-4, 2-7\n",np.round(dif@desc,2))
np.savez("/work/projection_variants.npz",**saved,descriptors=desc)
