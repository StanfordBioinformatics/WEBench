# WHY: Project spatial weight templates onto the three-dimensional DC color
# subspace of conv1. This is least squares between weight-derived tensors.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
A=np.load("/work/static_weights.npz")
T=np.load("/work/spatial_templates.npz")
np.set_printoptions(precision=2,suppress=True,linewidth=180)
def trans2(D):
    K=A["conv2_w"]
    n,co,h,w=D.shape
    O=np.zeros((n,32,(h-1)*2+5,(w-1)*2+3))
    for y in range(5):
        for x in range(3):
            O[:,:,y:y+2*h:2,x:x+2*w:2]+=np.einsum("noyx,oi->niyx",D,K[:,:,y,x],optimize=True)
    return O
dc=A["conv1_w"].sum((2,3))
# Color-subspace coefficients, with ridge damping to avoid unstable inversion.
Q=np.linalg.solve(dc.T@dc+0.1*np.eye(3),dc.T)
glyph=np.array(list(" .:-=+*#%@"))
save={}
for mode in ["signed","contrastclip"]:
    D=T[mode+"_3"]
    if mode=="contrastclip":
        D=np.maximum(D-D.mean(0),0)
    D=trans2(D)
    C=np.einsum("ci,niyx->ncyx",Q,D,optimize=True)
    save[mode+"_conv1_coeff"]=D
    save[mode+"_color_coeff"]=C
    print("\nMODE",mode,"aggregate color coefficients:\n",C.sum((2,3)))
    for u in [0,1,2,3,5,6,7,8,11]:
        G=gaussian_filter(C[u],(0,1,1))
        G=zoom(G,(1,12/G.shape[1],18/G.shape[2]),order=1)
        vals=[G.sum(0),G[0]-G[2]]
        chars=[]
        for v in vals:
            lo,hi=np.quantile(v,[.02,.98])
            chars.append(glyph[np.clip(((v-lo)/(hi-lo)*9).astype(int),0,9)])
        print("unit",u,"  light/dark (left), red-minus-blue (right)")
        for l,r in zip(*chars):
            print("".join(l)+"    "+"".join(r))
np.savez_compressed("/work/color_templates.npz",**save)
