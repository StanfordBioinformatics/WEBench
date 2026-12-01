# WHY: Compute class-to-conv5 weight alignments and tensor summaries, without inputs or activations.
import numpy as np
z=np.load("/work/weights.npz")
C=z["fc2_w"]; C=C-C.mean(0)
F=z["fc1_w"]; B=z["conv6_w"].sum((2,3)); A=z["conv5_w"].sum((2,3))
names=["Aby","Bea","Box","Mau","Coc","Pyr","Chin","Maine","Per","Pug","Rag","Blue","Siam","Sph","Wheat","York"]
print("j name fc2norm bias")
for j in range(16):
    print(j,names[j],round(np.linalg.norm(C[j]),3),round(float(z["fc2_b"][j]),3))
Ds={}
for mode in ["signed","posF","posB","posFB"]:
    FF=np.maximum(F,0) if "F" in mode else F
    BB=np.maximum(z["conv6_w"],0).sum((2,3)) if "B" in mode else B
    D=C@FF@BB
    D=D/np.linalg.norm(D,axis=1)[:,None]
    Ds[mode]=D
    M=D@A
    stats=np.stack([D@z["conv5_b"],M.mean(1),
                    np.linalg.norm(M,axis=1),
                    np.maximum(M,0).sum(1),
                    np.minimum(M,0).sum(1)],axis=1)
    print("\n",mode,"columns: bias_alignment, mean_path, norm_path, positive_sum, negative_sum")
    for j in range(16): print(j,names[j],np.round(stats[j],3))
print("\nConv5 row statistics:")
rowmean=z["conv5_w"].mean((1,2,3))
print("rowmean percentiles",np.quantile(rowmean,[0,.1,.25,.5,.75,.9,1]))
print("rowmean / rowstd percentiles",np.quantile(rowmean/z["conv5_w"].std((1,2,3)),[0,.1,.25,.5,.75,.9,1]))
print("corr rowmean-bias",np.corrcoef(rowmean,z["conv5_b"])[0,1])
np.savez("/work/directions.npz",**Ds)
