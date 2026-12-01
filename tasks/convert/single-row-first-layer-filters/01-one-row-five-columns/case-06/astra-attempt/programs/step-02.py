# WHY: Analyze filter coefficients and natural-image covariance metrics without evaluating any network.
import numpy as np
z=np.load("/work/source_weights.npz")
w=z["conv1_w"]
np.set_printoptions(precision=3,suppress=True,linewidth=120)
for o in range(32):
    lum=w[o].sum(axis=0)
    print(f"\n{o}: RGB-summed spatial kernel; bias={z['conv1_b'][o]:.3f}")
    print(lum)
    print("luminance fraction:", np.linalg.norm(lum)/np.sqrt(3)/np.linalg.norm(w[o]))
    print("moments DC, dx, dy:", np.array([lum.sum(), (lum*np.arange(-2,3)[None,:]).sum(), (lum*np.arange(-1,2)[:,None]).sum()]))
# All following computations are quadratic forms on weight tensors.
coords=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]])
d=np.linalg.norm(coords[:,None,:]-coords[None,:,:],axis=-1)
line=np.arange(5,10)
Ccolor=np.full((3,3),.9)+.1*np.eye(3)
for rho in [.8,.9,.95,.98]:
    Csp=rho**d
    C=np.kron(Ccolor,Csp)
    wf=w.reshape(32,45)
    v0=np.einsum("oi,ij,oj->o",wf,C,wf)
    projection=Csp[np.ix_(line,np.arange(15))]
    projection=np.linalg.solve(Csp[np.ix_(line,line)],projection)
    wp=(w.reshape(32,3,15)@projection.T).reshape(32,15)
    Cline=np.kron(Ccolor,Csp[np.ix_(line,line)])
    vp=np.einsum("oi,ij,oj->o",wp,Cline,wp)
    ws=w.sum(axis=2).reshape(32,15)
    vs=np.einsum("oi,ij,oj->o",ws,Cline,ws)
    cross=np.kron(Ccolor,Csp[:,line])
    dot=np.einsum("oi,ij,oj->o",wf,cross,ws)
    print("\nrho:",rho)
    print("source metric norm:",np.round(np.sqrt(v0),3))
    print("sum norm / source norm:",np.round(np.sqrt(vs/v0),3))
    print("sum correlation:",np.round(dot/np.sqrt(v0*vs),3))
    print("projection correlation:",np.round(np.sqrt(vp/v0),3))
    if rho==.9:
        print("Spatial projection from upper row:",projection[:,:5])
