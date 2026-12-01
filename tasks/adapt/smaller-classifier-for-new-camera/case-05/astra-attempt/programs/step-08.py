# WHY: Build first-layer weights by projecting source filters through an analytic camera operator.
from pathlib import Path
Path("/work/build_first.py").write_text(r'''
import sys
sys.path.insert(0,"/work")
from transfer_lib import *
from numpy.polynomial.hermite import hermgauss
S=np.load("/work/source_weights.npz"); O=np.load("/work/weight_offsets.npz")
P=np.load("/work/photo_metric.npz")
m=P["rgb_mean"]; co=P["coef"]; leng=P["lengths"]; directions=P["directions"]
def photo_cov(a,b):
    d2=((a[:,None]-b[None,:])**2).sum(-1)
    K=np.zeros((3,len(a),3,len(b)))
    for li,l in enumerate(leng):
        R=(d2==0).astype(float) if l==0 else np.exp(-d2/(2*l*l))
        Col=sum(co[li,j]*np.outer(c,c) for j,c in enumerate(directions))
        K+=np.einsum("cd,uv->cudv",Col,R)
    return K.reshape(3*len(a),3*len(b))
blur=S["cam_blur"]; gain=float(S["cam_gain"][0]); mix=S["cam_mix"]; gamma=S["cam_gamma"]
pc=coords(11,11); kb=np.outer(blur,blur).ravel()
Cb=photo_cov(pc,pc).reshape(3,121,3,121)
Cb=np.einsum("u,cudv,v->cd",kb,Cb,kb)/16
mean_u=gain*mix@(.5+.25*m); cov_u=gain**2*mix@Cb@mix.T
h,hw=hermgauss(56); hw=hw/np.sqrt(np.pi)
nh,nw=hermgauss(20); nw=nw/np.sqrt(np.pi)
qmean=[]; ds=[]; residual=[]; nonlin=[]
for c in range(3):
    sd=np.sqrt(cov_u[c,c]); u=mean_u[c]+np.sqrt(2)*sd*h
    clipped=np.clip(u,0,1)
    ns=np.sqrt(S["cam_noise"][0]**2+S["cam_noise"][1]**2*clipped)
    q=np.clip(clipped[:,None]+np.sqrt(2)*ns[:,None]*nh[None,:],0,1)**gamma[c]
    eq=q@nw; eq2=(q*q)@nw
    mq=hw@eq; vq=hw@eq2-mq*mq
    slope=hw@((u-mean_u[c])*eq)/cov_u[c,c]
    q0=clipped**gamma[c]; mq0=hw@q0
    slope0=hw@((u-mean_u[c])*q0)/cov_u[c,c]
    nv=max(hw@(q0*q0)-mq0*mq0-slope0*slope0*cov_u[c,c],0)
    qmean.append(mq);ds.append(slope);residual.append(max(vq-slope*slope*cov_u[c,c],1e-8));nonlin.append(nv)
qmean=np.array(qmean); ds=np.array(ds); residual=np.array(residual)*16; nonlin=np.minimum(np.array(nonlin)*16,residual)
R=gain*ds[:,None]*mix
mcam=4*qmean-2
print("Camera affine response slopes:",ds)
print("Camera standardized centering offset:",mcam)
print("Camera residual metric variances:",residual)
# Exact optical/mosaic/phase geometry for the linear camera operator.
grid=np.array([(y,x) for y in range(-7,9) for x in range(-7,9)])
lookup={tuple(p):i for i,p in enumerate(grid)}
noisegrid=np.array([(y,x) for y in range(-1,3) for x in range(-1,3)])
nlookup={tuple(p):i for i,p in enumerate(noisegrid)}
B=np.zeros((4,27,3,len(grid))); N=np.zeros((4,27,3,len(noisegrid)))
phases=[(0,0),(0,1),(1,0),(1,1)]
mosaic=[[(0,0,1.)],[(0,1,.5),(1,0,.5)],[(1,1,1.)]]
for ph,(py,px) in enumerate(phases):
    for c in range(3):
        for sy in range(-1,2):
            for sx in range(-1,2):
                j=c*9+(sy+1)*3+(sx+1)
                y,x=py+sy,px+sx
                N[ph,j,c,nlookup[(y,x)]]=1
                by,bx=2*(y//2),2*(x//2)
                for oy,ox,mw in mosaic[c]:
                    for ky in range(-5,6):
                        for kx in range(-5,6):
                            idx=lookup[(by+oy+ky,bx+ox+kx)]
                            B[ph,j,:,idx]+=R[c]*mw*blur[ky+5]*blur[kx+5]
B=B.reshape(4,27,-1);N=N.reshape(4,27,-1)
K=photo_cov(grid,grid)
nd2=((noisegrid[:,None]-noisegrid[None,:])**2).sum(-1)
Cnl=.65*np.outer(np.sqrt(nonlin),np.sqrt(nonlin))+.35*np.diag(nonlin)
Kn=np.kron(Cnl,np.exp(-nd2/18))+np.kron(np.diag(np.maximum(residual-nonlin,0)),np.eye(16))
Bavg=B.mean(0); Navg=N.mean(0)
M=Bavg@K@Bavg.T+Navg@Kn@Navg.T
M+=np.eye(27)*(.003*np.trace(M)/27)
A=np.zeros((32,3,len(grid)))
for y in range(-1,2):
    for x in range(-2,3):
        A[:,:,lookup[(y,x)]]=S["conv1_w"][:,:,y+1,x+2]
A=A.reshape(32,-1)
Gsrc=A@K@A.T
U=np.linalg.solve(M,(A@K@Bavg.T).T).T
ratio=np.sqrt(np.diag(Gsrc)/np.maximum(np.einsum("oi,ij,oj->o",U,M,U),1e-12))
ratio=np.clip(ratio,.75,1.8); U*=ratio[:,None]
beta=S["conv1_b"]+S["conv1_w"].sum((2,3))@m
importance=np.sqrt((S["conv2_w"]**2).sum(axis=(0,2,3)))
w,newbeta,off,T=conic_compress(U.reshape(32,3,3,3),beta,O["offset1"],16,M,importance)
# Pooling correction from norms of phase-difference filter tensors.
D=[]
for pairs in [[(0,1),(2,3)],[(0,2),(1,3)]]:
    Dk=np.zeros((27,27))
    for i,j in pairs:
        db=B[i]-B[j];dn=N[i]-N[j]
        Dk+=(db@K@db.T+dn@Kn@dn.T)/2
    D.append(Dk)
a=w.reshape(16,-1)
shift=sum(np.sqrt(np.maximum(np.einsum("oi,ij,oj->o",a,d,a),0)) for d in D)/np.sqrt(2*np.pi)
b=newbeta-w.sum((2,3))@mcam-shift
Gnew=a@M@a.T
Csrc=angular_metric(Gsrc,O["offset1"])
Cnew=angular_metric(Gnew,off)
print("Camera kernel norm equalization range:",ratio.min(),ratio.max())
print("First-layer pool correction range:",shift.min(),shift.max())
print("First-layer coefficient range:",w.min(),w.max())
np.savez("/work/first_transfer.npz",w=w,b=b,beta=newbeta,offset=off,map=T,
         Csrc=Csrc,Cnew=Cnew,photo_Gsrc=Gsrc,cam_metric=M,
         phase_Dh=D[0],phase_Dv=D[1])
''')
exec(compile(Path("/work/build_first.py").read_text(),"/work/build_first.py","exec"))
