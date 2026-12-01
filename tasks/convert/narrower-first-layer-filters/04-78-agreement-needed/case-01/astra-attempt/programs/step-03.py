# WHY: Inspect the Fourier spectrum of the weight tensors, not network responses to images.
import numpy as np
z=np.load("/work/source_weights.npz")
w=z["conv1_w"]
n=128
fy=2*np.pi*np.fft.fftfreq(n)
fx=fy.copy()
ys=np.arange(-1,2)
xs=np.arange(-2,3)
ey=np.exp(-1j*fy[:,None]*ys)
ex=np.exp(-1j*fx[:,None]*xs)
F=np.einsum("ouvc,hu,kc->ohkv", w.transpose(0,2,1,3),ey,ex,optimize=True)
# F has axes output, vertical frequency, horizontal frequency, input colour.
rgb=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
rgb/=np.linalg.norm(rgb,axis=1,keepdims=True)
G=np.einsum("ohkc,ac->ohka",F,rgb)
power=np.sum(np.abs(G)**2,axis=0)
r=np.sqrt(fy[:,None]**2+fx[None,:]**2)
print("DC colour-axis powers",np.round(power[0,0],4))
for lo,hi in [(0,.2),(.2,.4),(.4,.7),(.7,1),(1,1.5),(1.5,2),(2,2.5),(2.5,3),(3,4.5)]:
    m=(r>=lo)&(r<hi)
    print("radius",lo,hi, "mean colour powers",np.round(power[m].mean(axis=0),3))
print("axis colour powers (horizontal / vertical):")
for freq in [0,.25,.5,.75,1,1.5,2,2.5,np.pi]:
    k=int(round(freq*n/(2*np.pi)))%n
    print(freq,np.round(power[0,k],2),np.round(power[k,0],2))
np.savez("/work/weight_spectrum.npz", frequency=fy, F=F, rgb=rgb, colour_power=power)
