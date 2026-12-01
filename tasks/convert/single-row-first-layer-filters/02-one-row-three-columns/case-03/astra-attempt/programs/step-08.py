# WHY: Optimize a weight-only tensor-product objective, preserving DC sums and per-color spectral norms.
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize
D=np.load("/work/source_weights.npz")
K=np.load("/work/conversion_designs.npz")
J=np.load("/work/composite_geometry.npz")
A=D["conv2_w"]; V=K["V"]; T=K["T"]; C=K["C"]
w=D["conv1_w"].reshape(32,3,15)
imp2=(A*A).sum((0,2,3))
# A T-orthonormal basis for the two zero-sum 1x3 coefficient directions.
B0=np.array([[-1.,1.],[0.,-2.],[1.,1.]])
ev,U=np.linalg.eigh(B0.T@T@B0)
basis=B0@U@np.diag(1/np.sqrt(ev))
assert np.max(np.abs(basis.sum(0)))<1e-10
assert np.max(np.abs(basis.T@T@basis-np.eye(2)))<1e-10
u0=w.sum(2)[:,:,None]*K["base"]
projected=np.einsum("cm,ocp->omp",V,K["projected"]-u0)
initial=np.einsum("cm,ocp->omp",V,K["color"]-u0)
bp=projected@T@basis
bi=initial@T@basis
radius=np.linalg.norm(bi,axis=2)
theta0=np.arctan2(bi[:,:,1],bi[:,:,0])

# Linear coefficient map from 64 detail coordinates to composite convolution kernels.
design=np.zeros((64,11,9,32,2))
for y in range(5):
    for x in range(3):
        for z in range(3):
            design[:,2*y+1,2*x+1+z,:,:]+=A[:,:,y,x,None]*basis[z]
design=design.reshape(64,99,64)
Cbig=J["C"]
weighted_design=np.einsum("pq,oqv->opv",Cbig,design,optimize=True)
H2=np.einsum("opv,opw->vw",design,weighted_design,optimize=True)
H2=(H2+H2.T)/2
H1=np.diag(np.repeat(imp2,2))
def compose_first(first):
    out=np.zeros((64,3,11,9))
    for y in range(5):
        for x in range(3):
            out[:,:,2*y+1,2*x+1:2*x+4]+=np.einsum("oi,icv->ocv",A[:,:,y,x],first)
    return out.reshape(64,3,99)
src_mode=np.einsum("cm,ocp->omp",V,J["source"])
base_mode=np.einsum("cm,ocp->omp",V,compose_first(u0))
g2=np.einsum("opv,omp->mv",weighted_design,src_mode-base_mode,optimize=True)
newb=np.zeros_like(bi)
angles=np.zeros((32,3))
print("H2/H1 trace ratio:",np.trace(H2)/np.trace(H1))
for m in range(3):
    r=radius[:,m]
    g1=(imp2[:,None]*bp[:,m,:]).reshape(64)
    g=g1+g2[m]
    H=H1+H2
    start=theta0[:,m]
    def fg(delta):
        th=start+delta
        z=np.column_stack((r*np.cos(th),r*np.sin(th)))
        dz=np.column_stack((-r*np.sin(th),r*np.cos(th)))
        zf=z.ravel()
        grad_z=2*(H@zf-g)
        val=zf@H@zf-2*g@zf
        grad=(grad_z.reshape(32,2)*dz).sum(1)
        return val,grad
    bound=np.pi/8
    opt=minimize(fg,np.zeros(32),jac=True,method="L-BFGS-B",
                 bounds=[(-bound,bound)]*32,
                 options={"maxiter":500,"ftol":1e-13,"gtol":1e-9})
    angles[:,m]=opt.x
    th=start+opt.x
    newb[:,m,:]=np.column_stack((r*np.cos(th),r*np.sin(th)))
    print("color mode",m,"success",opt.success,"objective change",fg(opt.x)[0]-fg(np.zeros(32))[0],
          "median/max angle degrees",np.median(np.abs(opt.x))*180/np.pi,np.max(np.abs(opt.x))*180/np.pi)
newdetail=np.einsum("cm,omp->ocp",V,newb@basis.T)
refined=u0+newdetail
print("max DC error:",np.max(np.abs(refined.sum(2)-w.sum(2))))
E1=lambda z,c:np.einsum("ocp,cd,pq,odq->o",z,K["Q"],c,z,optimize=True)
E2=lambda z:np.einsum("ocp,cd,pq,odq->o",z,K["Q"],Cbig,z,optimize=True)
for name,z in [("color",K["color"]),("refined",refined)]:
    embedded=np.zeros_like(w); embedded[:,:,6:9]=z
    ee1=np.sum(imp2*E1(embedded-w,C))
    comp=compose_first(z)
    ee2=E2(comp-J["source"]).sum()
    print(name,"first coefficient error",ee1,"composite coefficient error",ee2,
          "combined",ee1+ee2,"composite norm ratio",np.sqrt(E2(comp).sum()/J["source_energy"].sum()),
          "max weight",np.max(np.abs(z)))
np.savez("/work/refined_design.npz",conv1_w=refined[:,:,None,:],conv1_b=D["conv1_b"],
         angles=angles,basis=basis)
