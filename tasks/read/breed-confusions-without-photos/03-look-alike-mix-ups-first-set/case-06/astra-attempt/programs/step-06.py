# WHY: Check robustness of class color and texture associations using only weight-matrix algebra.
import numpy as np
from scipy.linalg import svd
w=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=160)
groups=([0,1,3,7],[2,4,5,6])
A=w["conv1_w"]; C=A.sum((2,3))
# Frobenius-orthogonal decomposition into spatially constant and zero-DC filter parts.
AC=A.mean((2,3),keepdims=True)
tex=np.linalg.norm((A-AC).reshape(32,-1),axis=1)
dc=np.linalg.norm(C,axis=1)/np.sqrt(15)
lum=A.sum(1)/np.sqrt(3)
high=np.sqrt((np.diff(lum,axis=1)**2).sum((1,2))+(np.diff(lum,axis=2)**2).sum((1,2)))
smooth=np.linalg.norm(lum.reshape(32,-1),axis=1)
B=np.c_[C,tex,high,smooth]
print("filter descriptor names: RGB DC, zero-DC norm, finite-difference norm, luminance norm")
K={}
for i in range(2,7):
    a=w[f"conv{i}_w"].sum((2,3))
    if i==4:
        b=np.eye(96)
        for g in range(4): b[24*g:24*(g+1),24*g:24*(g+1)]+=a[24*g:24*(g+1)]
        a=b
    K[i]=a
F=w["fc2_w"]@w["fc1_w"]
results={}
for style in ("positive_center","positive","center_linear","svd_ridge"):
    for group in groups:
        d=F[group]-F[group].mean(0)
        for i in (6,5,4,3,2):
            a=K[i]
            if style=="positive_center":
                d=np.maximum(d,0)@a
                d-=d.mean(0)
            elif style=="positive":
                d=np.maximum(d,0)@a
            elif style=="center_linear":
                a=a-a.mean(0,keepdims=True)-a.mean(1,keepdims=True)+a.mean()
                d=d@a
            else:
                u,s,vh=svd(a,full_matrices=False)
                ridge=np.median(s)**2
                d=d@((u*(s/(s*s+ridge)))@vh)
            d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-12
        d-=d.mean(0)
        desc=d@B
        color=np.linalg.lstsq(C,d.T,rcond=None)[0].T
        results[style+"_"+"".join(map(str,group))]=d
        print("\n",style,group)
        print("descriptor associations\n",desc)
        print("least-squares RGB directions\n",color)
        print("brightness",color.sum(1),"warmth",color[:,0]-color[:,2])
sp=np.load("/work/spatial_templates.npz")
for norm in ("raw","unitnorm"):
    d=sp[norm+"_filtermass"].copy()
    for group in groups:
        d[group]-=d[group].mean(0)
    print("\nspatial",norm,"descriptor associations\n",d@B)
    color=np.linalg.lstsq(C,d.T,rcond=None)[0].T
    print("spatial",norm,"RGB least-squares\n",color)
np.savez("/work/descriptor_paths.npz",**results)
