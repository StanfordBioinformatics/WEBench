# WHY: Save the analytically derived candidate and prepare synthetic inputs
# solely to verify folding through EXECUTE. Only camera/reconstruction equations
# are applied here; no network output or hidden activation is computed.
import numpy as np
D=np.load("/work/source_arrays.npz")
P=np.load("/work/reconstruction.npz")
N=np.load("/work/lmmse.npz")
answer={k:np.asarray(N[k],dtype=np.float64) for k in N.files}
np.savez("/work/answer.npz",**answer)

h,w=np.meshgrid(np.arange(64)/63,np.arange(64)/63,indexing="ij")
p=np.empty((4,3,64,64),dtype=np.float64)
p[0]=0.5
p[1]=np.stack([0.15+0.7*w,0.1+0.8*h,0.2+0.6*(h+w)/2])
p[2]=np.stack([0.5+0.3*np.sin(17*w+7*h),
               0.5+0.25*np.cos(9*w-13*h),
               0.5+0.2*np.sin(11*h+5*w)])
p[3]=np.random.default_rng(71).uniform(0,1,(3,64,64))
y=np.empty_like(p)
for a in range(2):
    for b in range(2):
        y[:,:,a::2,b::2]=np.einsum("kc,nchw->nkhw",
                                  D["cam_resp"][a,b],p[:,:,a::2,b::2])
xc=(y-0.5)/0.25
cells=xc.reshape(4,3,32,2,32,2).transpose(0,1,3,5,2,4).reshape(4,12,32,32)
reconstructed_cells=np.einsum("ij,njhw->nihw",P["R"],cells)+P["bias"][None,:,None,None]
xr=reconstructed_cells.reshape(4,3,2,2,32,32).transpose(0,1,4,2,5,3).reshape(4,3,64,64)
np.save("/work/verify_camera.npy",xc)
np.save("/work/verify_reconstructed.npy",xr)
print("Arrays:",len(answer))
print("Maximum absolute submitted entry:",max(np.abs(a).max() for a in answer.values()))
print("Camera right-inverse residual:",np.max(np.abs(P["T"]@P["L"]-np.eye(5))))
print("Verification input absolute maxima:",np.abs(xc).max(),np.abs(xr).max())
print("Changed arrays:",[k for k in answer if not np.array_equal(answer[k],D[k])])
