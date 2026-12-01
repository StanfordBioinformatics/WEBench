# WHY: Finalize the analytic, variance-preserving adaptation and prepare an EXECUTE-only
# equivalence test against an unfused reference. No neural layer is evaluated here.
import numpy as np
S=np.load("/work/source_weights.npz")
Q=np.load("/work/reconstruction.npz")
A=S["conv1_w"].reshape(96,12)
M=Q["M"]; T=Q["T"]; b=Q["b"]; C=Q["covariance"]
Vhat=T@M@C@M.T@T.T
vhat=np.einsum("oi,ij,oj->o",A,Vhat,A)
ratio=vhat/S["bn1_var"]
# Preserve precisely the source's normalized marginal variance, including BN epsilon.
newvar=ratio*(S["bn1_var"]+1e-5)-1e-5
assert np.min(newvar)>0
net={k:np.array(S[k],dtype=np.float64) for k in S.files if k!="cam_resp"}
net["conv1_w"]=(A@T).reshape(96,3,2,2)
net["bn1_mean"]=S["bn1_mean"]-A@b
net["bn1_var"]=newvar
np.savez("/work/answer.npz",**net)

ref={k:np.array(S[k],dtype=np.float64) for k in S.files if k!="cam_resp"}
ref["bn1_var"]=newvar.copy()
np.savez("/work/unfused_reference.npz",**ref)

# Procedural images are used solely for testing the algebraic folding identity.
i,j=np.meshgrid(np.arange(64),np.arange(64),indexing="ij")
p=np.empty((4,3,64,64))
p[0]=np.array([.45,.36,.28])[:,None,None]
p[1,0]=.5+.22*np.sin(i/15)+.12*np.cos(j/9)
p[1,1]=.45+.18*np.sin(i/17)+.14*np.cos(j/12)
p[1,2]=.4+.17*np.sin(i/13)+.15*np.cos(j/14)
grey=.45+.18*np.sin(i*.35)+.12*np.cos(j*.4)
p[2]=grey[None]+np.array([.1,.02,-.07])[:,None,None]
disc=((i-32)**2+(j-30)**2<17**2).astype(float)
for c in range(3):
    p[3,c]=.2+.1*c+(.48-.1*c)*disc+.05*np.sin((i+j)/6)
p=np.clip(p,0,1)
R=S["cam_resp"]
y=np.zeros_like(p)
for a in range(2):
    for bb in range(2):
        y[:,:,a::2,bb::2]=np.einsum("kc,ncij->nkij",R[a,bb],p[:,:,a::2,bb::2])
xcam=4*y-2
blocks=xcam.reshape(4,3,32,2,32,2).transpose(0,2,4,1,3,5).reshape(4,32,32,12)
reconstructed_blocks=blocks@T.T+b
xrec=reconstructed_blocks.reshape(4,32,32,3,2,2).transpose(0,3,1,4,2,5).reshape(4,3,64,64)
inputs=np.concatenate([xcam,xrec],axis=0)
assert np.max(abs(inputs))<100
np.save("/work/folding_test.npy",inputs)
print("Final BN1 variance range",newvar.min(),newvar.max())
print("Maximum test input magnitude",np.max(abs(inputs)))
print("Camera consistency on reconstructed test inputs",
      np.max(abs(reconstructed_blocks@M.T+Q["offset"]-blocks)))
print("Saved final candidate and unfused reference; first four inputs are camera images, last four reconstructions.")
