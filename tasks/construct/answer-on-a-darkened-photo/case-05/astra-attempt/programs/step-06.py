# WHY: Build the first three blocks using only parameter geometry, fixed spatial projections, and algebraic darkening coefficients.
import numpy as np, sys
sys.path.insert(0,"/work")
from weight_design import *
S=np.load("/work/source_weights.npz")
E=np.load("/work/early_stage.npz")
B=np.load("/work/bias_coordinates.npz")
G=np.load("/work/input_geometry.npz")
mu=G["rgb_mean"]; var=np.diag(G["color"])
pixel_mean=(mu+2)/4; pixel_var=var/16
concentration=pixel_mean*(1-pixel_mean)/pixel_var-1
slope=2*(pixel_mean*concentration+1)/(concentration+2)
shift=(1-slope)*mu+.25*(var+mu*mu)-1
print("Bounded-prior darkening coefficients:",slope,shift)
ey,ex,rho,white=G["params"][:4]
def project_custom(w,old,new,axis,ell):
    old=np.asarray(old,float); new=np.asarray(new,float)
    def cov(a,b):
        d=a[:,None]-b[None,:]
        return (1-white)*np.exp(-d*d/(2*ell*ell))+white*(np.abs(d)<1e-10)
    C=cov(new,new); P=np.linalg.solve(C,cov(new,old))
    z=np.linalg.solve(C,np.ones(len(new))); z/=z.sum()
    P+=z[:,None]*(1-P.sum(0))[None,:]
    return np.moveaxis(np.moveaxis(w,axis,-1)@P.T,-1,axis)
def normalize_basis(P,R,anchor,importance,target):
    ww=np.asarray(importance)**2
    m=(P.T@(ww*anchor))/(np.sum(ww[:,None]*P*P,axis=0)+1e-30)
    m=np.maximum(m,.03)
    R=R*(target/m)[:,None]
    P=P*(m/target)[None,:]
    return P,R,np.full(P.shape[1],target),anchor-P@np.full(P.shape[1],target)
w1=S["conv1_w"]*slope[None,:,None,None]
b1=S["conv1_b"]+np.einsum("oihw,i->o",S["conv1_w"],shift)
w1=project_custom(w1,[-2,-1,0,1,2],[-1,0,1],3,ex)
pos=np.array([(y,x) for y in range(3) for x in range(3)])
dy=pos[:,None,0]-pos[None,:,0]; dx=pos[:,None,1]-pos[None,:,1]
Csp=(1-white)*np.exp(-.5*((dy/ey)**2+(dx/ex)**2))+white*np.eye(9)
Lc=np.linalg.cholesky(G["color"]); Ls=np.linalg.cholesky(Csp)
z=np.einsum("oip,ij->ojp",w1.reshape(32,3,9)@Ls,Lc)
A1=np.c_[z.reshape(32,-1),b1+w1.sum((2,3))@mu]
M1=np.c_[w1.reshape(32,-1),b1]
P1,R1,info1=coalesce(M1,A1,16,E["importance1"],trials=60,seed=101)
P1,R1,m1,d1=normalize_basis(P1,R1,B["anchor1"],E["importance1"],.4)
print("c1 parameter error:",info1["relative_error"],"coordinate residual RMS",np.sqrt(np.mean(d1*d1)))

w2=contract_input(S["conv2_w"],P1)
w2=project_axis(w2,[-2,-1,0,1,2],[-1,0,1],2,ell=1.5)
b2=S["conv2_b"].copy()
A2=metric_centered(w2,b2,m1,ell=1.5,scale=.6,bias_scale=.8)
M2=np.c_[w2.reshape(64,-1),b2]
P2,R2,info2=coalesce(M2,A2,32,E["importance2"],trials=48,seed=102)
P2,R2,m2,d2=normalize_basis(P2,R2,B["anchor2"],E["importance2"],.4)
print("c2 parameter error:",info2["relative_error"],"coordinate residual RMS",np.sqrt(np.mean(d2*d2)))

w3=contract_input(S["conv3_w"],P2)
# Linear part of the 2x2 pooling footprint, with dilation-two taps.
w3p=np.zeros((96,32,6,6))
for y in range(3):
    for x in range(3):
        w3p[:,:,2*y:2*y+2,2*x:2*x+2]+=.25*w3[:,:,y,x,None,None]
w3p=project_axis(w3p,[-2,-1,0,1,2,3],[-1,0,1],2,ell=1.4)
w3p=project_axis(w3p,[-2,-1,0,1,2,3],[-1,0,1],3,ell=1.4)
norm3=np.linalg.norm(S["conv3_w"].reshape(96,-1),axis=1)
pool_offset=.4*norm3/np.median(norm3)
b3=S["conv3_b"]+pool_offset
A3=metric_centered(w3p,b3,m2,ell=1.25,scale=.6,bias_scale=.8)
M3=np.c_[w3p.reshape(96,-1),b3]
P3,R3,info3=coalesce(M3,A3,48,E["importance3"],trials=48,seed=103)
P3,R3,m3,d3=normalize_basis(P3,R3,B["anchor3"],E["importance3"],.8)
print("c3 parameter error:",info3["relative_error"],"coordinate residual RMS",np.sqrt(np.mean(d3*d3)))

out=dict(c1_w=R1[:,:-1].reshape(16,3,3,3),c1_b=R1[:,-1],
         c2_w=R2[:,:-1].reshape(32,16,3,3),c2_b=R2[:,-1],
         c3_w=R3[:,:-1].reshape(48,32,3,3),c3_b=R3[:,-1],
         P1=P1,P2=P2,P3=P3,m1=m1,m2=m2,m3=m3,d1=d1,d2=d2,d3=d3,
         slope=slope,shift=shift,pool_offset=pool_offset)
np.savez("/work/three_blocks.npz",**out)
