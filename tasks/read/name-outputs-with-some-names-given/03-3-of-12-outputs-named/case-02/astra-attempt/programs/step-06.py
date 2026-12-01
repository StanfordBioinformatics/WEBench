# WHY: Orthogonally decompose classifier-weight geometry and inspect residual
# anchor similarities; all directions come from the supplied weights.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.array(W["fc2_w"]);A-=A.mean(axis=0)
dog=np.array([0,1,4,5,6,8,9,10,11])
cat=np.array([2,3,7])
def cos(z):
    return z@z.T/np.maximum(np.outer(np.linalg.norm(z,axis=1),np.linalg.norm(z,axis=1)),1e-20)
out={}
for name,z in [("fc2",A),("head_product",A@W["fc1_w"])]:
    print(name)
    for remove in [0,1,2]:
        dirs=[z[cat].mean(axis=0)-z[dog].mean(axis=0),
              z[[0,8,9]].mean(axis=0)-z[[4,6,11]].mean(axis=0)]
        y=z-z[dog].mean(axis=0)
        if remove:
            q=np.linalg.qr(np.column_stack(dirs[:remove]))[0]
            y=y-(y@q)@q.T
        c=cos(y[dog])
        print("removed directions",remove,"dog order",dog)
        print(c)
        out[name+f"_{remove}"]=c
    # Within each proposed colour cluster, print anchor-difference alignments.
    for us in [[0,8,9],[4,6,11],[2,3,7]]:
        yy=z[us]-z[us].mean(axis=0)
        dirs=np.array([z[10]-z[1],z[5]-z[1],z[10]-z[5]])
        scores=yy@dirs.T/np.maximum(np.outer(np.linalg.norm(yy,axis=1),np.linalg.norm(dirs,axis=1)),1e-20)
        print("units",us,"vs [Cocker-Staffie, Pointer-Staffie, Cocker-Pointer]:\n",scores)
np.savez("/work/residual_geometry.npz",**out)
