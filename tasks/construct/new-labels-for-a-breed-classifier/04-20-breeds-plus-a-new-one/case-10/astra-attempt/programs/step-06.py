# WHY: Express the color-derived contrast as a weight-only combination of existing affine classifiers.
import numpy as np
A=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
C=A-A.mean(0); bc=b-b.mean()
G=np.load("/work/color_geometry.npz")
dc=G["color_warmth"]; d=G["warmth"]
coef=np.linalg.lstsq(C.T,dc,rcond=1e-10)[0]
dp=coef@C
names=["Aby","Bir","Bom","Mau","Coon","Per","Rag","Blue","Bulldog","Pit",
       "Basset","Beagle","Boxer","Kees","Leo","MinPin","Newf","Pug","Sam","Staff"]
print("color direction norm",np.linalg.norm(dc),"in-head norm",np.linalg.norm(dp),
      "residual",np.linalg.norm(dc-dp))
print("color transfer coefficients")
for n,c in zip(names,coef):
    print(n,round(float(c),5))
print("direction means: full, color, projected color",
      np.mean(d),np.mean(dc),np.mean(dp))
for frac in [0.,.25,.5,1.]:
    delta=(1-frac)*dp+frac*d
    v=C[3]+delta
    coeff=np.zeros(20); coeff[3]=1
    coeff+=(1-frac)*coef
    coeff[0]+=frac; coeff[7]-=frac
    print("noncolor fraction",frac,"norm",np.linalg.norm(v),
          "centered mean",v.mean(),"bias",coeff@b,
          "cos cats",np.round(C[:8]@v/np.linalg.norm(C[:8],axis=1)/np.linalg.norm(v),3))
np.savez("/work/color_logit_transfer.npz", coefficients=coef, direction=dp)
