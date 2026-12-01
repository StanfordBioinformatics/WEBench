# WHY: Compute an angular Gram metric of head coefficient rows, using weight norms and inner products only.
# No inputs, sampled features, outputs, or hidden activations are evaluated.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
HA=A+D1[4]/.6
HB=B+D2[4]/.6
heads=[(HA,HB),(A,B)]+[(A+D1[j],B+D2[j]) for j in range(10)]
group_contrast=np.zeros(12)
group_contrast[[4,6,11]]=1/3
group_contrast[[0,1,2,3,5,7,8,9,10]]=-1/9
def gram(X,Y):
    nx=np.linalg.norm(X,axis=1)
    ny=np.linalg.norm(Y,axis=1)
    c=np.clip((X@Y.T)/np.outer(nx,ny),-1,1)
    theta=np.arccos(c)
    return np.outer(nx,ny)*(np.sin(theta)+(np.pi-theta)*c)/(2*np.pi)
for alpha in [0, .25, 1, 4, 16]:
    # A family of coefficient-space metrics emphasizing a common input-channel direction.
    P=np.eye(129)
    u=np.r_[np.ones(128)/np.sqrt(128),0.]
    P+= (np.sqrt(1+128*alpha)-1)*np.outer(u,u)
    X0=HA@P
    C0=HB[:,:128]-HB[:,:128].mean(axis=0)
    bb0=HB[:,-1]-HB[:,-1].mean()
    K00=gram(X0,X0)
    E0=np.linalg.norm(X0,axis=1)/np.sqrt(2*np.pi)
    baseline=np.trace(C0@K00@C0.T)+2*bb0@(C0@E0)+bb0@bb0
    print("\nCommon-mode metric alpha",alpha,"reference norm",np.sqrt(baseline))
    for idx,(a,b) in enumerate(heads[1:]):
        X=a@P
        C=b[:,:128]-b[:,:128].mean(axis=0)
        bb=b[:,-1]-b[:,-1].mean()
        K=gram(X,X);Kcross=gram(X,X0)
        E=np.linalg.norm(X,axis=1)/np.sqrt(2*np.pi)
        delta_bias=bb-bb0
        Q=C@K@C.T+C0@K00@C0.T-C@Kcross@C0.T-C0@Kcross.T@C.T
        mean_delta=C@E-C0@E0
        Q+=np.outer(mean_delta,delta_bias)+np.outer(delta_bias,mean_delta)+np.outer(delta_bias,delta_bias)
        print("source" if idx==0 else idx-1,
              "relative distance",np.sqrt(max(0,np.trace(Q))/baseline),
              "sink-contrast distance",np.sqrt(max(0,group_contrast@Q@group_contrast)),
              "mean-coefficient contrast",group_contrast@(mean_delta+delta_bias))
