# WHY: Compare larger-scale texture descriptors of conv3 weight motifs.
# This is a static cross-scale consistency check, not a behavioral test.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=140)
T=np.load("/work/third_filter_motifs.npz")["T"]
Y=T.mean(1); Y-=Y.mean((1,2),keepdims=True)
P=np.abs(np.fft.fft2(Y,s=(64,64)))**2
fy=np.fft.fftfreq(64)[:,None]; fx=np.fft.fftfreq(64)[None,:]
r2=fx*fx+fy*fy
tot=P.sum((1,2))+1e-12
den=(P*r2).sum((1,2))+1e-12
dx=(P*(fx*fx-fy*fy)).sum((1,2))
xy=(P*2*fx*fy).sum((1,2))
des=np.stack([
    den/tot,
    np.sqrt(dx*dx+xy*xy)/den,
    (P*(r2<.02)).sum((1,2))/tot,
    (Y**4).sum((1,2))/((Y*Y).sum((1,2))**2+1e-12),
    T.mean((2,3))[:,0]-T.mean((2,3))[:,2]
],1)
des=(des-des.mean(0))/(des.std(0)+1e-12)
D=np.load("/work/center_motifs.npz")
for key in ["False_l4","True_l4"]:
    A=np.maximum(D[key],0).mean((2,3)); A/=A.sum(1,keepdims=True)
    Z=A@des; Z=(Z-Z.mean(0))/(Z.std(0)+1e-12)
    print(key,"[fine, anisotropic, broad, localized, warm]\n",Z)
D=np.load("/work/pair_motifs.npz")
for pair in ["0_9","3_7","6_11","5_8","1_4","5_10","8_10"]:
    A=np.maximum(D[pair+"_l4"],0).mean((2,3)); A/=A.sum(1,keepdims=True)
    print(pair,"pair descriptor difference",np.round((A@des)[0]-(A@des)[1],3))
