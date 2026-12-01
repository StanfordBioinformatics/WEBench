# WHY: Compose convolution kernels and solve bias/weight equations; all operands come from weights.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load('/work/weights_copy.npz')
K1=z['conv1_w']; K2=z['conv2_w']
# Spatially averaged linear weight matrices, accounting for boundary multiplicities.
for i,sz in [(2,32),(3,16),(5,8),(6,8)]:
    K=z[f'conv{i}_w']; kh,kw=K.shape[2:]
    dil=2 if i==3 else 1
    fh=1-np.abs(np.arange(kh)-kh//2)*dil/sz
    fw=1-np.abs(np.arange(kw)-kw//2)*dil/sz
    A=np.einsum('oihw,h,w->oi',K,fh,fw)
    r=lsq_linear(A,-z[f'conv{i}_b'],bounds=(0,3))
    print("bias equation",i,"residual RMS",np.mean((A@r.x+z[f'conv{i}_b'])**2)**.5,
          "solution quantiles",np.round(np.quantile(r.x,[0,.25,.5,.75,1]),3))
    if i==2:
        print("layer1 coefficient solution",np.round(r.x,3))
        np.save('/work/bias_equation_coefficients.npy',r.x)
P=np.load('/work/intermediate_row.npz')['2']
results={}
for typ in ['signed','positive']:
    A=K2 if typ=='signed' else np.maximum(K2,0)
    T=np.zeros((64,3,11,9))
    for h in range(5):
        for w in range(3):
            T[:,:,h*2:h*2+3,w*2:w*2+5] += np.einsum('oi,ichw->ochw',A[:,:,h,w],K1)
    results[typ]=T
    dc=T.sum((2,3))
    L=T.sum(1)/np.sqrt(3)
    spec=np.abs(np.fft.rfft2(L,s=(32,32)))**2
    fy=np.fft.fftfreq(32)[:,None]; fx=np.fft.rfftfreq(32)[None,:]
    radius=(fy*fy+fx*fx)**.5
    bands=np.stack([spec[:,radius<.12].sum(1),
                    spec[:,(radius>=.12)&(radius<.3)].sum(1),
                    spec[:,radius>=.3].sum(1)],1)
    bands/=bands.sum(1,keepdims=True)+1e-12
    print("\nconv2 composition",typ)
    for k in [3,11,13,15,25,26,32,35,40,45,47,61]:
        print(k,"bias",round(z['conv2_b'][k],3),"RGB",np.round(dc[k],3),
              "spectral bands",np.round(bands[k],3))
    print("class RGB association",np.round(P@dc,3))
    print("class spectral association",np.round((P@bands)/P.sum(1,keepdims=True),3))
np.savez('/work/conv2_composite_kernels.npz',**results)
