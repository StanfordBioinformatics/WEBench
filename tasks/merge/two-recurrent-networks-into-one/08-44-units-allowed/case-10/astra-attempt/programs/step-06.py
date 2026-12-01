# WHY: Construct three analytic 44-unit designs before any behavior tests.
# Reduction uses only source weights and covariance formulas from the input law.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
S=np.load("/work/sources.npz")
D=np.load("/work/linear_analysis.npz")
J=np.load("/work/joint_analysis.npz")
T=J["T"]; f=J["f"]; u=J["u"]; c=J["c"]
G=u[:,:8]; d=u[:,8]
varcontrol=65/192
m=np.arange(16,65)
varrandom=np.mean(m*(m+1))/(3*64**2)
m=np.arange(32,65)
varpulse=np.mean(m*m)/64**2 * (2/25)
R0=np.diag([varcontrol]*3+[varrandom]*3+[varpulse,0.75*varpulse])
R0[6,7]=R0[7,6]=0.25*varpulse
forcing=G@R0@G.T
fk=np.eye(15)
for k in range(1,49):
    fk=fk@f
    R=np.zeros((8,8))
    R[:3,:3]=np.eye(3)*varcontrol*np.maximum(np.arange(8,49)-k,0).mean()/28
    if k<=2:
        R[6:8,6:8]=R0[6:8,6:8]*(0.5 if k==1 else 1/6)
    cross=fk@G@R@G.T
    forcing+=cross+cross.T
Pcov=solve_discrete_lyapunov(f,forcing)
meanop=np.linalg.solve(np.eye(15)-f,d[:,None])
Pcov+=meanop@meanop.T

rowweights=[]
for p in ["A","B"]:
    N=D[p+"_N"]
    wh=S[p+"_W_hh"].reshape(3,64,64)
    bh=S[p+"_b_hh"].reshape(3,64)
    influence=np.linalg.norm(S[p+"_V"][:,N],axis=0)
    resetbound=0.25*(np.abs(bh[2,N])+np.sum(np.abs(wh[2][np.ix_(N,N)]),axis=1)+1)
    rowweights.extend([np.ones(4), influence*resetbound, influence*0.5, influence])
rowweights=np.concatenate(rowweights)
cw=c*rowweights[:,None]
Pwhite=solve_discrete_lyapunov(f,u@u.T)

def balance(P,C):
    Q=solve_discrete_lyapunov(f.T,C.T@C)
    ep,E=np.linalg.eigh((P+P.T)/2)
    assert ep.min()>0
    R=E*np.sqrt(ep)
    e,B=np.linalg.eigh((R.T@Q@R+R.T@Q.T@R)/2)
    order=np.argsort(e)[::-1]
    hsv=np.sqrt(e[order]); B=B[:,order]
    right=R@B@np.diag(1/np.sqrt(hsv))
    left=np.linalg.inv(right)
    return right,left,hsv

manifest={}
scale=1e-5
for label,P,C in [("balanced",Pwhite,c),("covariance",Pcov,c),("sensitivity",Pcov,cw)]:
    right,left,hsv=balance(P,C)
    R=right[:,:14]; L=left[:14]
    fr=L@f@R; ur=L@u
    mapping=T@R/scale
    net=dict(W_ih=np.zeros((132,8)),W_hh=np.zeros((132,44)),
             b_ih=np.zeros(132),b_hh=np.zeros(132),
             V=np.zeros((8,44)),c=np.concatenate([S["A_c"],S["B_c"]]))
    wi=net["W_ih"].reshape(3,44,8)
    wh=net["W_hh"].reshape(3,44,44)
    bi=net["b_ih"].reshape(3,44)
    bh=net["b_hh"].reshape(3,44)
    bi[0,:14]=100
    bi[1,:14]=-100
    wi[2,:14]=scale*ur[:,:8]
    wh[2,:14,:14]=fr
    bi[2,:14]=scale*ur[:,8]
    for j,p in enumerate(["A","B"]):
        N=D[p+"_N"]; oldL=D[p+"_L"]
        start=14+15*j
        slots=np.arange(start,start+15)
        srcwi=S[p+"_W_ih"].reshape(3,64,8)
        srcwh=S[p+"_W_hh"].reshape(3,64,64)
        srcbi=S[p+"_b_ih"].reshape(3,64)
        srcbh=S[p+"_b_hh"].reshape(3,64)
        localmap=mapping[49*j:49*(j+1)]
        for g in range(3):
            wi[g,slots]=srcwi[g,N]
            bi[g,slots]=srcbi[g,N]
            bh[g,slots]=srcbh[g,N]
            wh[g][np.ix_(slots,slots)]=srcwh[g][np.ix_(N,N)]
            wh[g][np.ix_(slots,np.arange(14))]=srcwh[g][np.ix_(N,oldL)]@localmap
        net["V"][4*j:4*j+4,:14]=S[p+"_V"][:,oldL]@localmap
        net["V"][4*j:4*j+4,start:start+15]=S[p+"_V"][:,N]
    path="/work/"+label+".npz"
    np.savez(path,**net)
    print(label, "last HSV",hsv[-3:],"spectral radius",max(abs(np.linalg.eigvals(fr))),
          "max coefficient",max(np.max(np.abs(a)) for a in net.values()))
    manifest[label+"_R"]=R
    manifest[label+"_L"]=L
    manifest[label+"_hsv"]=hsv
np.savez("/work/reductions.npz",**manifest,R0=R0,Pcov=Pcov)
print("Covariances",varcontrol,varrandom,varpulse)
# Inputs are generated here, but no network is evaluated.
rng=np.random.default_rng(94017)
X=np.zeros((32,256,8))
for i in range(len(X)):
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            X[i,t:min(t+length,256),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-a,a+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=int(rng.integers(32,65))*rng.choice([-1,1])/64
            v=rng.choice([1,-1,0],p=[0.5,0.25,0.25])
            X[i,t:min(t+length,256),6]=a
            X[i,t:min(t+length,256),7]=v*a
            t+=length
        else:
            t+=1
np.save("/work/test_inputs.npy",X)
for i in range(8):
    np.save(f"/work/test_batch_{i}.npy",X[4*i:4*i+4])
np.save("/work/test_first3.npy",X[:3])
