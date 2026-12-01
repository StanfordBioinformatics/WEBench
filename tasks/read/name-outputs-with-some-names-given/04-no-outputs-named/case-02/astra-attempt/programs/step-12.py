# WHY: Measure orientation balance and spatial spread of weight-derived
# motifs, with no source-network execution or fitting to examples.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=140)
T=np.load("/work/second_filter_motifs.npz")["T"].mean(1)
T-=T.mean((1,2),keepdims=True)
P=np.abs(np.fft.fft2(T,s=(32,32)))**2
fy=np.fft.fftfreq(32)[:,None]; fx=np.fft.fftfreq(32)[None,:]
den=(P*(fx*fx+fy*fy)).sum((1,2))+1e-12
dx=(P*(fx*fx-fy*fy)).sum((1,2))
xy=(P*(2*fx*fy)).sum((1,2))
anis=np.sqrt(dx*dx+xy*xy)/den
D=np.load("/work/center_motifs.npz")
for key in ["False_l3","True_l3"]:
    A=np.maximum(D[key],0).mean((2,3))
    A/=A.sum(1,keepdims=True)+1e-12
    z=A@anis
    print(key,"anisotropy z-score",np.round((z-z.mean())/z.std(),3))
for key in ["False_l4","True_l4","False_l2","True_l2"]:
    A=np.maximum(D[key],0).sum(1)
    H,L=A.shape[1:]
    y,x=np.mgrid[:H,:L]
    A/=A.sum((1,2),keepdims=True)+1e-12
    cy=(A*y).sum((1,2)); cx=(A*x).sum((1,2))
    sy=np.sqrt((A*(y-cy[:,None,None])**2).sum((1,2)))
    sx=np.sqrt((A*(x-cx[:,None,None])**2).sum((1,2)))
    Z=np.stack([sx,sy,sx/sy,cy],1)
    Z=(Z-Z.mean(0))/(Z.std(0)+1e-12)
    print(key,"[width,height,aspect,vertical center]\n",Z)
