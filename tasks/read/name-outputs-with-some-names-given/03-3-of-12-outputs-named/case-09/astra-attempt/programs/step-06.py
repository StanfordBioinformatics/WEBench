# WHY: Compose transposed weight tensors into spatial templates. Rectification is
# applied only to weight-derived coefficients; no forward network is evaluated.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
A=np.load("/work/static_weights.npz")
F=A["fc2_w"]-A["fc2_w"].mean(0)
def trans(D,K,stride=1,dilation=1):
    n,co,h,w=D.shape
    ko,ci,kh,kw=K.shape
    assert co==ko
    H=(h-1)*stride+dilation*(kh-1)+1
    B=(w-1)*stride+dilation*(kw-1)+1
    O=np.zeros((n,ci,H,B))
    for y in range(kh):
        for x in range(kw):
            z=np.einsum("noyx,oi->niyx",D,K[:,:,y,x],optimize=True)
            O[:,:,y*dilation:y*dilation+h*stride:stride,
                x*dilation:x*dilation+w*stride:stride]+=z
    return O
def normalize(D):
    return D/np.maximum(np.linalg.norm(D.reshape(len(D),-1),axis=1)[:,None,None,None],1e-12)
R=np.zeros((96,96,3,3))
for g in range(4):
    R[g*24:g*24+24,g*24:g*24+24]=A["conv4_w"][g*24:g*24+24]
R[np.arange(96),np.arange(96),1,1]+=1
saved={}
for mode in ["signed","clip","contrastclip"]:
    D=F.copy()
    if mode=="clip": D=np.maximum(D,0)
    if mode=="contrastclip": D=np.maximum(D-D.mean(0),0)
    D=(D@A["fc1_w"])[:,:,None,None]
    for layer,K,s,d in [(6,A["conv6_w"],1,1),(5,A["conv5_w"],1,1),
                         (4,R,1,1),(3,A["conv3_w"],1,2),
                         (2,A["conv2_w"],2,1),(1,A["conv1_w"],2,1)]:
        if layer==3:
            D=np.repeat(np.repeat(D,2,2),2,3)/4
        if mode=="clip": D=np.maximum(D,0)
        if mode=="contrastclip": D=np.maximum(D-D.mean(0),0)
        D=normalize(D)
        D=trans(D,K,s,d)
        if layer in [5,3,1]: saved[f"{mode}_{layer}"]=D
    print("MODE",mode,"shape",D.shape)
    # Display smoothed luminance of the final weight template, normalized per unit.
    glyph=np.array(list(" .:-=+*#%@"))
    for u in range(12):
        L=gaussian_filter(D[u].sum(0),2)
        L=zoom(L,(18/L.shape[0],24/L.shape[1]),order=1)
        lo,hi=np.quantile(L,[.02,.98])
        z=np.clip(((L-lo)/(hi-lo)*9).astype(int),0,9)
        print("unit",u,"RGB tensor sums",np.round(D[u].sum((1,2)),3))
        print("\n".join("".join(glyph[row]) for row in z))
np.savez_compressed("/work/spatial_templates.npz",**saved)
