# WHY: Stage an existing candidate and create a final input-only robustness set; no weights are fitted.
import numpy as np, shutil
from scipy.ndimage import map_coordinates
X=np.load("/work/calibration.npy").reshape(16,8,8)
yy,xx=np.mgrid[0:8,0:8]
Y=[]
for i,img in enumerate(X):
    angle=np.deg2rad((1 if i%2==0 else -1)*(8+2*(i%4)))
    sx=.85+.10*(i%4)
    sy=.90+.08*((3*i)%4)
    tx=.20*(1 if (i//2)%2==0 else -1)
    ty=.20*(1 if (i//4)%2==0 else -1)
    x=xx-3.5-tx; y=yy-3.5-ty
    qx=(np.cos(angle)*x+np.sin(angle)*y)/sx+3.5
    qy=(-np.sin(angle)*x+np.cos(angle)*y)/sy+3.5
    z=map_coordinates(img,[qy,qx],order=1,mode="nearest")
    z[:,0]=img[:,0]
    z[:,7]=img[:,7]
    Y.append(np.round(np.clip(z,0,1)*16)/16)
Y=np.asarray(Y).reshape(16,64)
np.save("/work/robust_affine.npy",Y)
shutil.copyfile("/work/candidates/h50_a1.npz","/work/answer.npz")
F=np.load("/work/answer.npz")
print("Staged:",[(k,F[k].shape,str(F[k].dtype),float(np.abs(F[k]).max())) for k in F.files])
print("Affine input RMS change:",np.sqrt(np.mean((Y-X.reshape(16,64))**2)))
