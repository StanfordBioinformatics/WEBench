# WHY: Inspect traces of weight tensors and scale/bias calibration, without evaluating any input.
import numpy as np
from scipy.special import ndtr
for name,setup in [("tensor_16","tensor_setup"),("pooled_tensor_16","pooled_setup")]:
    S=np.load("/work/"+setup+".npz")
    Z=np.load("/work/"+name+"_factor.npz")
    O=S["O"]; A=Z["A"]; ts=S["t"]; t=Z["t"]
    phs=np.exp(-ts*ts/2)/np.sqrt(2*np.pi)
    ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    print(name)
    for label,c,d in [
        ("sum of output amplitudes",np.ones(128),np.ones(24)),
        ("quadratic tensor trace",phs/np.sqrt(2),ph/np.sqrt(2)),
        ("fourth tensor double trace",(ts*ts-1)*phs/np.sqrt(24),(t*t-1)*ph/np.sqrt(24))]:
        target=O@c; error=target-A@d
        print(label,"target norm",np.linalg.norm(target),"residual norm",np.linalg.norm(error))
    print("Bias correction norm",np.linalg.norm(np.load("/work/"+name+".npz")["fc1_b"]-S["d"]))
    print("Thresholds",t)
