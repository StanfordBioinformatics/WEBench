# WHY: Form products and summaries of weights to inspect class-associated filter directions.
# These are algebraic weight products, not activations or outputs for an input.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=150)
A={k:np.asarray(v) for k,v in W.items()}
C=A["conv1_w"]
rgb=C.sum((2,3))
lum=np.ones(3)/np.sqrt(3)
lumkern=np.einsum("ocij,c->oij",C,lum)
tex=np.linalg.norm(lumkern-lumkern.mean((1,2))[:,None,None],axis=(1,2))
color=np.linalg.norm(C-C.mean(axis=1,keepdims=True),axis=(1,2,3))
print("conv1: channel, RGB sums, luminance texture norm, colour norm, bias")
for i in range(32):
    print(i,np.round(rgb[i],3),round(tex[i],3),round(color[i],3),round(A["conv1_b"][i],3))
B={}
for l in [2,3,5,6]:
    B[l]=A[f"conv{l}_w"].sum((2,3))
B[4]=np.eye(96)
for i in range(96):
    B[4][i,(i//24)*24:(i//24+1)*24]+=A["conv4_w"][i].sum((1,2))
H=A["fc2_w"]-A["fc2_w"].mean(axis=0)
out={}
for mode in ["signed","positive","backward_positive","centered","energy"]:
    z=H.copy()
    chain=[A["fc1_w"],B[6],B[5],B[4],B[3],B[2]]
    for b in chain:
        if mode=="positive": b=np.maximum(b,0)
        if mode=="centered": b=b-b.mean(axis=0,keepdims=True)
        if mode=="energy": b=b*np.abs(b)
        z=z@b
        if mode=="backward_positive": z=np.maximum(z,0)
        z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
    out[mode]=z
    print("\nMODE",mode)
    print("class to RGB sums\n",z@rgb)
    print("top first-layer channels",np.argsort(z,axis=1)[:,-6:][:,::-1])
np.savez("/work/path_summaries.npz",**out,rgb=rgb,tex=tex,color=color)
D=H@A["fc1_w"]
print("\nhead product row cosine")
print((D@D.T)/np.sqrt(np.outer((D*D).sum(1),(D*D).sum(1))))
print("attention correlation with head product",D@A["attn_q"]/np.linalg.norm(D,axis=1))
