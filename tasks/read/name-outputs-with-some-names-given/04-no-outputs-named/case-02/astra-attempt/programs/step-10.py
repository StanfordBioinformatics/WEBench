# WHY: Compose first- and second-layer weight motifs and measure their spectra.
# Class associations come solely from saved reverse weight directions.
import numpy as np, sys
from scipy.ndimage import gaussian_filter
sys.path.insert(0,"/work")
from reverse_ops import adjoint
np.set_printoptions(precision=3,suppress=True,linewidth=160)
# Each row of conv2 is a weight-defined direction over a 5x3 filter grid.
Q=np.maximum(W["conv2_w"],0)
T=adjoint(Q,W["conv1_w"],(11,9),stride=2)
Y=T.mean(1)
# Separate color DC from luminance texture.
dc=T.mean((2,3))
Y=Y-Y.mean((1,2),keepdims=True)
P=np.abs(np.fft.fft2(Y,s=(32,32)))**2
fy=np.fft.fftfreq(32)[:,None]; fx=np.fft.fftfreq(32)[None,:]
r2=fx*fx+fy*fy
total=P.sum((1,2))+1e-12
descs=np.stack([
    (P*r2).sum((1,2))/total,
    (P*(fx*fx-fy*fy)).sum((1,2))/total,
    (P*(r2<.04)).sum((1,2))/total,
    dc[:,0]-dc[:,2],
    dc.mean(1),
    np.sum(Y**4,axis=(1,2))/(np.sum(Y*Y,axis=(1,2))**2+1e-12)
],axis=1)
descs=(descs-descs.mean(0))/(descs.std(0)+1e-12)
np.savez("/work/second_filter_motifs.npz",T=T,desc=descs)
for path,key in [
    ("/work/center_motifs.npz","False_l3"),
    ("/work/center_motifs.npz","True_l3"),
    ("/work/reverse_motifs.npz","plain_level3")]:
    A=np.maximum(np.load(path)[key],0).mean((2,3))
    A/=A.sum(1,keepdims=True)+1e-12
    Z=A@descs
    Z=(Z-Z.mean(0))/(Z.std(0)+1e-12)
    print(key,"[fine, vertical-lines, broad, warm, light, localized]\n",Z)
