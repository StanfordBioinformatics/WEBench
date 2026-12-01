# WHY: Compare weight-energy balance under analytic spectral metrics; no inputs,
# network outputs, or activations are computed.
import numpy as np
from scipy.optimize import nnls
z = np.load("/work/source_weights.npz")
q = np.array([[1,1,1],[1,0,-1],[1,-2,1]], dtype=float)
q /= np.linalg.norm(q, axis=1, keepdims=True)
wc = np.einsum("ac,ochw->oahw",q,z["conv1_w"]).reshape(32,3,15)
pos=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
delta=pos[:,None,:]-pos[None,:,:]
N=256
f=2*np.pi*np.fft.fftfreq(N)
r2=f[:,None]**2+f[None,:]**2
down=np.sum(z["conv2_w"]**2,axis=(0,2,3))
def C(power,blur):
    a=np.fft.ifft2((r2+(2*np.pi/64)**2)**(-power/2)*np.exp(-blur**2*r2)).real
    a/=a[0,0]
    return a[delta[:,:,0]%N,delta[:,:,1]%N]
records=[]
for power in np.arange(1.8,3.21,0.1):
    for blur in np.arange(0.0,0.71,0.1):
        energies=np.stack([
            np.einsum("oj,jk,ok->o",wc[:,a],C(power+(0.3 if a else 0),blur),wc[:,a])
            for a in range(3)],axis=1)
        A=energies/down[:,None]
        coeff,err=nnls(A,np.ones(32))
        records.append((err/np.sqrt(32),power,blur,coeff,energies@coeff/down))
records.sort(key=lambda x:x[0])
print("Lowest weight-energy imbalance: RMS, power, blur, colour metric scales")
for rec in records[:12]:
    print(round(rec[0],4),round(rec[1],2),round(rec[2],2),np.round(rec[3],4))
print("Representative choices:")
for power,blur in [(2.0,0.4),(2.3,0.3),(2.4,0.4),(2.6,0.4),(2.8,0.5),(3.0,0.3)]:
    rec=min(records,key=lambda r:abs(r[1]-power)+abs(r[2]-blur))
    print(round(rec[1],2),round(rec[2],2),"imbalance",round(rec[0],4),
          "relative colour scales",np.round(rec[3]/rec[3][0],4))
print("Best diagnostic per-filter ratios:",np.round(records[0][4],3))
