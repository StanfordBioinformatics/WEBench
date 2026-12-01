# WHY: Measure class-aligned conv4 structure using products and decompositions of weights only.
import numpy as np
W=np.load("/work/source_weights.npz")
C=W["conv4_w"]; b=W["conv4_b"]
S=np.zeros((96,96))
for g in range(4):
    S[g*24:(g+1)*24,g*24:(g+1)*24]=C[g*24:(g+1)*24].sum((2,3))
A=W["conv5_w"].sum((2,3)); B=W["conv6_w"].sum((2,3))
H=W["fc1_w"]; F=W["fc2_w"]; F=F-F.mean(0)
def rn(x): return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12)
maps={}
maps["signed"]=F@H@B@A
maps["pos_tail"]=F@np.maximum(H,0)@np.maximum(B,0)@np.maximum(A,0)
maps["pos_spatial"]=F@np.maximum(H,0)@np.maximum(W["conv6_w"],0).sum((2,3))@np.maximum(W["conv5_w"],0).sum((2,3))
maps["relu_each"]=np.maximum(np.maximum(np.maximum(F@H,0)@B,0)@A,0)
maps["normalized"]=F@rn(H)@rn(B)@rn(A)
summaries={
    "bias":b,
    "rowsum":S.sum(1),
    "rowpos":np.maximum(S,0).sum(1),
    "rowneg":np.minimum(S,0).sum(1),
    "rownorm":np.linalg.norm(C.reshape(96,-1),axis=1),
    "self":S.diagonal(),
}
for name,M in maps.items():
    M=rn(M-M.mean(0))
    print("\nMAP",name)
    for s,v in summaries.items():
        z=M@(v-v.mean())
        print(s, np.round(z,3))
    proj=np.einsum("ij,ij->i",M@S,M)
    print("quadratic",np.round(proj,3))
    print("back norm",np.round(np.linalg.norm(M@(np.eye(96)+S),axis=1),3))
print("\nconv4 channel summaries")
for g in range(4):
    sl=slice(24*g,24*(g+1))
    print("group",g,"bias",np.round(b[sl],2))
    print("rowsum",np.round(S.sum(1)[sl],2))
    print("singular values",np.round(np.linalg.svd(S[sl,sl],compute_uv=False),3))
np.savez("/work/static_maps.npz", S=S, **maps, **summaries)
