# WHY: Construct weight-only spatial class templates using reverse linear operators, without evaluating any input.
import numpy as np
from scipy.ndimage import gaussian_filter
A={k:np.asarray(v) for k,v in W.items()}
def ct(z,w,shape,stride=1,pad=(0,0),dilation=1,groups=1):
    B,O,H,U=z.shape
    I=w.shape[1]*groups
    dest=np.zeros((B,I,*shape))
    og=O//groups; ig=I//groups
    for ky in range(w.shape[2]):
        ys=np.arange(H)*stride-pad[0]+ky*dilation
        sy=np.where((ys>=0)&(ys<shape[0]))[0]; dy=ys[sy]
        for kx in range(w.shape[3]):
            xs=np.arange(U)*stride-pad[1]+kx*dilation
            sx=np.where((xs>=0)&(xs<shape[1]))[0]; dx=xs[sx]
            if not len(sy) or not len(sx): continue
            for g in range(groups):
                src=z[:,g*og:(g+1)*og][:,:,sy][:,:,:,sx]
                block=np.einsum("bohw,oi->bihw",src,w[g*og:(g+1)*og,:,ky,kx],optimize=True)
                for yi,y in enumerate(dy):
                    dest[:,g*ig:(g+1)*ig,y,dx]+=block[:,:,yi,:]
    return dest
def norm(z):
    return z/(np.sqrt((z*z).mean(axis=tuple(range(1,z.ndim)),keepdims=True))+1e-10)
F=A["fc2_w"]-A["fc2_w"].mean(0)
results={}
for method in ["linear","positive","quad_positive"]:
    Q=F.copy()
    if method=="quad_positive":
        for inds in [[0,1,3,4],[2,5,6,7]]:
            Q[inds]-=Q[inds].mean(0)
    if method!="linear": Q=np.maximum(Q,0)
    Q=Q@A["fc1_w"]
    if method!="linear": Q=np.maximum(Q,0)
    z=np.zeros((8,128,8,8))
    z[:,:,3:5,3:5]=Q[:,:,None,None]/4
    for layer,shape,stride,pad,dil,groups in [
        (6,(8,8),1,(3,0),1,1),(5,(8,8),1,(0,3),1,1),
        (4,(8,8),1,(1,1),1,4)]:
        z0=z
        z=ct(z,A[f"conv{layer}_w"],shape,stride,pad,dil,groups)
        if layer==4: z+=z0
        if method!="linear": z=np.maximum(z,0)
        z=norm(z)
    # Uniform adjoint of the stated 2x2 pooling geometry; no input-dependent switches.
    z=np.repeat(np.repeat(z,2,axis=2),2,axis=3)/4
    for layer,shape,stride,pad,dil in [
        (3,(16,16),1,(2,2),2),(2,(32,32),2,(2,1),1),(1,(64,64),2,(1,2),1)]:
        z=ct(z,A[f"conv{layer}_w"],shape,stride,pad,dil,1)
        if layer>1 and method!="linear": z=np.maximum(z,0)
        z=norm(z)
    results[method]=z
np.savez("/work/spatial_weight_templates.npz",**results)
np.set_printoptions(precision=2,suppress=True,linewidth=160)
for method,z in results.items():
    print("\nMETHOD",method)
    print("Mean RGB coefficients by class",z.mean((2,3)))
    smooth=gaussian_filter(z,(0,0,2,2))
    for i,j in [(0,1),(3,4),(2,7),(5,6)]:
        d=smooth[i]-smooth[j]
        d/=np.sqrt(np.mean(d*d))+1e-9
        print("Pair",i,j,"RGB contrast",d.mean((1,2)))
        print("Coarse brightness contrast")
        print(np.round(d.mean(0).reshape(8,8,8,8).mean((1,3)),1))
