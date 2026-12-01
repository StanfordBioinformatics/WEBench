# WHY: Rescale weight-derived dictionaries by bias-derived channel scales, then
# invert the first-layer weight operator; no image or activation is evaluated.
import numpy as np,sys
from scipy.ndimage import gaussian_filter
sys.path.insert(0,"/work")
from weight_templates import inverse_kernel
H=np.load("/work/full_templates.npz")["h1"]
E=np.load("/work/conv1_weight_stats.npz")
R=np.zeros((12,32,48,48));R[:,:,:H.shape[2],:H.shape[3]]=H
out={}
np.set_printoptions(precision=3,suppress=True,linewidth=160)
for power in [0,.5,1,2]:
    T=R*E["sigma"][None,:,None,None]**power
    D=inverse_kernel(T,W["conv1_w"],(96,96),stride=(2,2),padding=(1,2),ridge=.1)
    out[str(power)]=D
    C=D.mean((2,3))
    # Separate luminance from chromatic direction, all relative across units.
    lum=C.mean(1);warm=C[:,0]-C[:,2];green=C[:,1]-(C[:,0]+C[:,2])/2
    V=np.stack([lum,warm,green],1)
    V=(V-V.mean(0))/(V.std(0)+1e-12)
    print("scale power",power,"[luminance, red-blue, green-opponent]\n",V)
np.savez("/work/scaled_dictionary_templates.npz",**out)
# First-layer coefficient summaries before projection, for the pointed-cat hypothesis.
for u in [1,8,10]:
    h=H[u].mean((1,2))*E["sigma"]
    print(u,"scaled coefficient mass",[(int(c),round(float(h[c]),3)) for c in np.argsort(h)[-12:][::-1]])
