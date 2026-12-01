# WHY: Construct fixed diagnostic images analytically, without evaluating the network or optimizing against its behavior.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(6021)
H=64
yy,xx=np.mgrid[-1:1:complex(H),-1:1:complex(H)]
colors={
"white":(0.88,0.86,0.81),"cream":(0.76,0.68,0.52),
"tan":(0.56,0.35,0.18),"brown":(0.30,0.18,0.11),
"black":(0.10,0.095,0.09),"bluegray":(0.38,0.40,0.43),
"gray":(0.56,0.55,0.53),"orange":(0.75,0.40,0.16)}
bgcolors={"neutral":(.43,.42,.40),"green":(.30,.40,.19)}
bank=[]; names=[]
for bgname,bg in bgcolors.items():
    for name,c in colors.items():
        n=gaussian_filter(rng.normal(size=(H,H)),1.1)
        n=n/(n.std()+1e-10)
        low=gaussian_filter(rng.normal(size=(H,H)),6)
        low=low/(low.std()+1e-10)
        mask=1/(1+np.exp(np.clip(22*((xx/.64)**2+((yy-.1)/.91)**2-1),-60,60)))
        shade=(.88+.10*np.sqrt(np.maximum(0,1-(xx/.7)**2))-.04*yy)
        fg=np.array(c)[None,None,:]*shade[:,:,None]+.025*n[:,:,None]
        back=np.array(bg)[None,None,:]+.04*low[:,:,None]+.01*n[:,:,None]
        image=mask[:,:,None]*fg+(1-mask[:,:,None])*back
        bank.append((np.clip(image,0,1).transpose(2,0,1)-.5)*4)
        names.append(bgname+"/"+name)
np.save("/work/probes_color.npy",np.array(bank,dtype=np.float32).reshape(16,-1))
print(list(enumerate(names)))
np.save("/work/probes_color_names.npy",np.array(names))
