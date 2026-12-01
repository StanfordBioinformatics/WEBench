# WHY: Analyze spatial kernel structure, spectra, and weight-derived class alignments; no inputs or activations are computed.
import numpy as np
z=np.load("/work/weights.npz")
q=np.load("/work/linear_descriptors.npz")
K=q["K"]; M=q["M"]
F=z["fc2_w"]-z["fc2_w"].mean(0)
A=z["conv5_w"].sum((2,3)); B=z["conv6_w"].sum((2,3))
pos=lambda x:np.maximum(x,0)
directions={}
directions["linear"]=F@z["fc1_w"]@B@A
directions["posfc2"]=pos(F)@z["fc1_w"]@B@A
directions["posfc1"]=pos(pos(F)@z["fc1_w"])@B@A
directions["posconv6"]=pos(pos(pos(F)@z["fc1_w"])@B)@A
directions["signedgate"]=pos(pos(F)@z["fc1_w"])@B@A
HF=K-K.mean((2,3),keepdims=True)
scale=np.sqrt((HF**2).sum((1,2,3)))
row_sum=M.sum(1)
b=z["conv4_b"]
print("correlations bias/rowsum",np.corrcoef(b,row_sum)[0,1])
print("conv4 spatial mean and energy")
print(np.round(K.sum((0,1)),3))
print(np.round((K*K).sum((0,1)),3))
print("SVs DC",np.round(np.linalg.svd(M,compute_uv=False)[:24],3))
print("SVs flat",np.round(np.linalg.svd(z["conv4_w"].reshape(96,-1),compute_uv=False)[:24],3))
for name,D in directions.items():
    D=D-D.mean(0)
    n=np.linalg.norm(D,axis=1)
    # The row sum is a weight statistic, not an evaluation on a feature input.
    cols=[D@b/n,D@row_sum/n,D@(row_sum+b)/n,
          np.einsum("ji,ik,jk->j",D,M,D)/(n*n),
          np.linalg.norm(D@M,axis=1)/n]
    print("\n",name,": bias, row-sum alignment, combined, self-gain, branch norm")
    for j in range(16):
        print(f"{j:2d}", " ".join(f"{v[j]:8.3f}" for v in cols))
np.savez("/work/directions.npz",**directions)
