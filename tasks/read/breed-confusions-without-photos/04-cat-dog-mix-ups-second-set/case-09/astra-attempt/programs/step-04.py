# WHY: Form preconditioned reverse weight products and compare their spatial structure, without forward network evaluation.
import numpy as np, sys
from scipy.ndimage import gaussian_filter
sys.path.insert(0,"/work")
from weight_templates import templates, ascii_image
np.set_printoptions(precision=4,suppress=True)
variants={}
for lam in [0.1, 1.0]:
    V={k:np.array(v) for k,v in W.items()}
    for k in ["conv1","conv2","conv3","conv4","conv5","conv6"]:
        w=V[k+"_w"]
        groups=4 if k=="conv4" else 1
        for g in range(groups):
            sl=slice(g*w.shape[0]//groups,(g+1)*w.shape[0]//groups)
            a=w[sl].reshape(w.shape[0]//groups,-1)
            c=a@a.T
            val,vec=np.linalg.eigh(c)
            # Regularized inverse Gram preconditioner is defined solely by the layer weights.
            inv=(vec*(1/(val+lam*np.mean(val))))@vec.T
            w[sl]=(inv@a).reshape(w[sl].shape)
    for mode in ["signed","positive"]:
        z=templates(V,mode=mode,seed="center",norm=False)
        z=(z+z[:,:,:,::-1])/2
        variants[f"{lam}_{mode}"]=z
        print("lambda",lam,"mode",mode)
        for u in range(8):
            print("UNIT",u,"relative RGB",np.round(z[u].mean((1,2))/(np.std(z[u])+1e-15),3))
            print(ascii_image(gaussian_filter(z[u].mean(0),1.5),20))
np.savez("/work/preconditioned_templates.npz",**variants)
