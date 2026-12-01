# WHY: Summarize saved weight-derived coefficient maps spatially and spectrally; these maps are not image responses.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=180)
D=np.load('/work/projected_weight_coefficients.npz')
X=D['input_signed_False']
X=X/np.linalg.norm(X.reshape(8,-1),axis=1)[:,None,None,None]
def coarse(x,k):
    h,w=x.shape[-2:]
    return x.reshape(*x.shape[:-2],k,h//k,k,w//k).mean((-3,-1))
for u in range(8):
    Y=X[u]-X.mean(0)
    rgb=coarse(Y,8)
    scale=np.linalg.norm(rgb)
    print("unit",u,"relative luminance\n",rgb.sum(0)/scale)
    print("relative red-blue\n",(rgb[0]-rgb[2])/scale)
# Normalized distribution of backward coefficients across first-layer filter shapes.
C=D['coeff_signed_False']; C=C/C.sum((1,2,3),keepdims=True)
F=W['conv1_w'].sum(1)
sp=np.abs(np.fft.fft2(F,s=(32,32),axes=(-2,-1)))**2
yy,xx=np.meshgrid(np.fft.fftfreq(32),np.fft.fftfreq(32),indexing='ij')
r=np.sqrt(xx**2+yy**2)
bands=[]
for a,b in [(0,.1),(.1,.2),(.2,.3),(.3,.4),(.4,.71)]:
    bands.append(sp[:,(r>=a)&(r<b)].sum(1)/sp.sum((1,2)))
bands=np.array(bands).T
print("conv1 spectral bands, weighted by each normalized coefficient profile\n",C.sum((2,3))@bands)
print("center-to-edge mass of coefficient maps")
for u in range(8):
    t=C[u].sum(0)
    yc,xc=np.indices(t.shape)
    print(u,"y/x",np.sum(t*yc),np.sum(t*xc),"var y/x",np.sum(t*(yc-15.5)**2),np.sum(t*(xc-15.5)**2))
