# WHY: Examine corner-weight differences and test availability of the original initialization generator; no network is run.
import numpy as np
s=np.load("/work/source.npz"); A=s["W1"]; b=s["b1"]
np.set_printoptions(precision=8,suppress=True,linewidth=200)
print("first 10 weights\n",A[:,:10])
print("corner weights plus bias\n",A[:,[0,1,2,27,28,55,756,783]]+b[:,None])
try:
    import torch
    print("torch",torch.__version__)
    torch.manual_seed(0)
    t=torch.empty(12,784).uniform_(-1/28,1/28).numpy()
    r=np.random.RandomState(0).randint(0,2**32,size=(12,784),dtype=np.uint32)
    n=((r&0xffffff).astype(float)/2**24*2-1)/28
    print("MT reconstruction max error",np.max(abs(t-n)))
    print("seed0 first weights",t[0,:8])
except ImportError as e:
    print("torch unavailable",e)
print("corner difference 0-1",A[:,0]-A[:,1])
print("corner difference 0-28",A[:,0]-A[:,28])
