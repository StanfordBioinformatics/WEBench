# WHY: Extend the recovered local covariance analytically and analyze whether
# conv2's linear weight component can recover information across neighboring cells.
import numpy as np
from scipy.linalg import eigh, block_diag
D=np.load('/work/source_arrays.npz')
Z=np.load('/work/reconstruction.npz')
C,H,K=Z['C'],Z['H'],Z['K']
Cp=C.reshape(3,4,3,4)
def cross(s,t):
    X=Cp[:,s,:,t]
    return (X+X.T)/2
V=sum(cross(s,s) for s in range(4))/4
Ax=sum(cross(s,t) for s,t in [(0,1),(2,3),(0,2),(1,3)])/4
Ad=(cross(0,3)+cross(1,2))/2
ev,U=np.linalg.eigh(V)
Vhalf=(U*np.sqrt(ev))@U.T
Vinv=(U/np.sqrt(ev))@U.T
rho,O=np.linalg.eigh(Vinv@Ax@Vinv)
B=Vhalf@O
rd=np.diag(O.T@Vinv@Ad@Vinv@O)
lam=-np.log(rho)
alpha=2*np.log(np.log(rd)/np.log(rho))/np.log(2)
print("Adjacent correlations by color mode:",rho)
print("Diagonal correlations:",rd)
print("Spatial power exponents:",alpha)
alpha=np.clip(alpha,.25,2.)
print("Color mode matrix:\n",B)
colors=[]; positions=[]
for i in range(5):
    for j in range(3):
        for c in range(3):
            for a in range(2):
                for b in range(2):
                    colors.append(c); positions.append([2*i+a,2*j+b])
colors=np.array(colors); positions=np.array(positions)
dist=np.linalg.norm(positions[:,None]-positions[None,:],axis=-1)
Cbig=sum(np.outer(B[colors,m],B[colors,m])*
         np.exp(-lam[m]*dist**alpha[m]) for m in range(3))
print("Extended covariance min eig:",np.linalg.eigvalsh(Cbig)[0])
print("Local covariance relative approximation error:",
      np.linalg.norm(Cbig[:12,:12]-C)/np.linalg.norm(C))
Hb=np.kron(np.eye(15),H)
Kb=np.kron(np.eye(15),K)
scale=D['bn1_g']/np.sqrt(D['bn1_var']+1e-5)
A1=scale[:,None]*D['conv1_w'].reshape(96,12)
W2=D['conv2_w'].transpose(0,2,3,1).reshape(64,15,96)
G=np.einsum('oki,ij->okj',W2,A1).reshape(64,180)
Llocal=G@Kb
Lwide=np.linalg.solve(Hb@Cbig@Hb.T,Hb@Cbig@G.T).T
Vg=np.einsum('oi,ij,oj->o',G,Cbig,G)
def relerr(L):
    E=G-L@Hb
    return np.einsum('oi,ij,oj->o',E,Cbig,E)/Vg
print("Linear-component variance / source BN2 variance:",
      np.quantile(.25*Vg/D['bn2_var'],[0,.1,.25,.5,.75,.9,1]))
print("Local linear-component relative error:",
      np.quantile(relerr(Llocal),[0,.1,.25,.5,.75,.9,1]))
print("Wide linear-component relative error:",
      np.quantile(relerr(Lwide),[0,.1,.25,.5,.75,.9,1]))
weighted=.25*Vg*D['bn2_g']**2/(D['bn2_var']+1e-5)
print("Weighted errors local/wide:",
      np.sum(weighted*relerr(Llocal))/weighted.sum(),
      np.sum(weighted*relerr(Lwide))/weighted.sum())
np.savez('/work/wide_design.npz',Cbig=Cbig,Hb=Hb,Kb=Kb,A1=A1,
         W2=W2,G=G,Llocal=Llocal,Lwide=Lwide,B=B,lam=lam,alpha=alpha)

# Weight-only bounds for freeing five first-layer channels.
S=H@C@H.T
T=A1@K
beta=D['bn1_b']+scale*(D['conv1_w'].reshape(96,12)@Z['mu']-D['bn1_mean'])
Gram=T@S@T.T+np.outer(beta,beta)
n=np.diag(Gram)
factor=Gram/n[None,:]
err=np.maximum(n[:,None]-Gram**2/n[None,:],0)
outnorm=np.sum((D['conv2_w']*
    (D['bn2_g']/np.sqrt(D['bn2_var']+1e-5))[:,None,None,None])**2,
    axis=(0,2,3))
score=outnorm[:,None]*err/4
np.fill_diagonal(score,np.inf)
alive=set(range(96)); protected=set(); mappings=[]
for step in range(5):
    opts=[(score[j,i],j,i) for j in alive-protected for i in alive if i!=j]
    value,j,i=min(opts)
    mappings.append((j,i,float(factor[j,i])))
    alive.remove(j); protected.add(i)
    print("Prune candidate",j,"onto",i,"signed scale",factor[j,i],
          "relative affine error",err[j,i]/n[j],
          "weighted bound",value)
np.save('/work/prune_map.npy',np.array(mappings))
