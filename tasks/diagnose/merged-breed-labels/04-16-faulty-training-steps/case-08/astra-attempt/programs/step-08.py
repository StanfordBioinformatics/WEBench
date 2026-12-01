# WHY: Construct a fixed, unlabeled diagnostic set for EXECUTE; no network evaluation or behavioral optimization occurs here.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(9041)
Y,X=np.mgrid[-1:1:64j,-1:1:64j]
colors=np.array([[.09,.085,.08],[.36,.40,.44],[.64,.63,.60],[.75,.57,.46]])
images=[]; names=[]
for style in range(4):
    for ci,c in enumerate(colors):
        for sigma in [.6,1.5,3.,6.]:
            t=gaussian_filter(rng.normal(size=(64,64)),sigma)
            t=t/t.std()
            field=np.clip(c[:,None,None]+.09*t[None],0,1)
            if style:
                bg=gaussian_filter(rng.normal(size=(3,64,64)),(0,5,5))
                bg=.43+.09*bg/bg.std()
                if style==1:
                    mask=(X/.70)**2+(Y/.80)**2<1
                elif style==2:
                    mask=((X/.62)**2+((Y-.08)/.72)**2<1)
                    mask |= (Y<-.30)&(Y>-.90)&(abs(X)>.23)&(abs(X)<.69)&((abs(X)-.23)>.45*(-Y-.30))
                else:
                    mask=(abs(X)<.68)&(abs(Y)<.73)
                mask=gaussian_filter(mask.astype(float),.7)
                field=field*mask[None]+np.clip(bg,0,1)*(1-mask[None])
                for side in [-1,1]:
                    eye=((X-side*.27)/.13)**2+((Y+.10)/.075)**2<1
                    iris=((X-side*.27)/.055)**2+((Y+.10)/.065)**2<1
                    field[:,eye]=np.array([.52,.49,.28])[:,None]
                    field[:,iris]=.035
                nose=(X/.09)**2+((Y-.23)/.065)**2<1
                field[:,nose]=.09 if ci!=0 else .025
                mouth=(abs(Y-(.38+.14*abs(X)))<.012)&(abs(X)<.19)
                field[:,mouth]=.08
            images.append((np.clip(field,0,1)-.5)/.25)
            names.append(f"shape{style}_color{ci}_scale{sigma}")
images=np.array(images,dtype=np.float32)
for k in range(4):
    np.save(f"/work/probes_shape_{k}.npy",images[k*16:(k+1)*16])
np.save("/work/probes_shape_names.npy",np.array(names))
print("Wrote 64 fixed probes in four batches.")
