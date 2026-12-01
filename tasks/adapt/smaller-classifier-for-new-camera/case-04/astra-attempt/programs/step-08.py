# WHY: Define kernel-space projection and channel-merging routines, then construct the compressed trunk from weights only.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from pathlib import Path

helpers = r'''
import numpy as np

def attenuation(kh,kw,size,dilation=1):
    y=(np.arange(kh)-kh//2)*dilation
    x=(np.arange(kw)-kw//2)*dilation
    return (1-np.abs(y)/size)[:,None]*(1-np.abs(x)/size)[None,:]

def spatial_metric(kh,kw,length=1.5):
    y,x=np.meshgrid(np.arange(kh),np.arange(kw),indexing="ij")
    return np.exp(-(np.abs(y.ravel()[:,None]-y.ravel()[None,:])+
                    np.abs(x.ravel()[:,None]-x.ravel()[None,:]))/length)

def project(w, dilation=1, width=.85, size=16, ridge=.004):
    kh,kw=w.shape[-2:]
    f=np.fft.fftfreq(64)*2*np.pi
    fy,fx=np.meshgrid(f,f,indexing="ij")
    y,x=np.meshgrid((np.arange(kh)-kh//2)*dilation,
                    (np.arange(kw)-kw//2)*dilation,indexing="ij")
    ty,tx=np.meshgrid(np.arange(-1,2),np.arange(-1,2),indexing="ij")
    sa=attenuation(kh,kw,size,dilation).ravel()
    ta=attenuation(3,3,size).ravel()
    old=np.exp(1j*(y.ravel()[:,None,None]*fy+x.ravel()[:,None,None]*fx))*sa[:,None,None]
    new=np.exp(1j*(ty.ravel()[:,None,None]*fy+tx.ravel()[:,None,None]*fx))*ta[:,None,None]
    metric=np.exp(-width**2*(fy**2+fx**2))
    metric/=metric.sum()
    h=np.einsum("kuv,luv,uv->kl",new.conj(),new,metric).real
    rhs=np.einsum("kuv,luv,uv->kl",new.conj(),old,metric).real
    lhs=np.block([[h+ridge*np.eye(9),ta[:,None]],
                  [ta[None,:],np.zeros((1,1))]])
    transform=np.linalg.solve(lhs,np.vstack([rhs,sa[None,:]]))[:9]
    result=np.einsum("oik,lk->oil",w.reshape(*w.shape[:2],-1),transform).reshape(*w.shape[:2],3,3)
    return result

def dc(w,size):
    return np.einsum("oiyx,yx->oi",w,attenuation(*w.shape[-2:],size))

def embedding(w,center,input_gram=None,length=1.5):
    o,i,kh,kw=w.shape
    sp=spatial_metric(kh,kw,length)
    ls=np.linalg.cholesky(sp+1e-9*np.eye(kh*kw))
    z=w.reshape(o,i,-1)@ls
    if input_gram is not None:
        li=np.linalg.cholesky(input_gram+1e-8*np.eye(i))
        z=np.einsum("oik,ij->ojk",z,li)
    return np.c_[z.reshape(o,-1),center]

def merge(w,b,mu,k,importance,center,embed=None,pool_scale=1.0):
    wn=w/mu[:,None,None,None]
    bn=b/mu
    cn=center/mu
    v=embedding(wn,cn) if embed is None else embed
    importance=np.maximum(importance,1e-8)
    mass=(mu*importance)**2
    mass/=np.mean(mass)
    groups=[[i] for i in range(len(mu))]
    means=v.copy(); masses=mass.copy()
    while len(groups)>k:
        d=((means[:,None,:]-means[None,:,:])**2).sum(2)
        cost=d*(masses[:,None]*masses[None,:])/(masses[:,None]+masses[None,:])
        np.fill_diagonal(cost,np.inf)
        p,q=np.unravel_index(np.argmin(cost),cost.shape)
        if p>q:p,q=q,p
        m=masses[p]+masses[q]
        means[p]=(masses[p]*means[p]+masses[q]*means[q])/m
        masses[p]=m
        groups[p]=groups[p]+groups[q]
        means=np.delete(means,q,axis=0); masses=np.delete(masses,q)
        del groups[q]
    labels=np.zeros(len(mu),dtype=int)
    for j,g in enumerate(groups):labels[g]=j
    # Lloyd refinement minimizes only the weighted kernel reconstruction objective.
    for _ in range(30):
        means=np.array([np.average(v[labels==j],axis=0,weights=mass[labels==j]) for j in range(k)])
        distance=((v[:,None,:]-means[None,:,:])**2).sum(2)
        new=np.argmin(distance,axis=1)
        if len(np.unique(new))<k or np.array_equal(new,labels):break
        labels=new
    proto_w=np.zeros((k,*w.shape[1:]))
    proto_b=np.zeros(k)
    gains=np.zeros(k)
    expansion=np.zeros((len(mu),k))
    for j in range(k):
        ids=np.flatnonzero(labels==j); ww=mass[ids]
        proto_w[j]=np.average(wn[ids],axis=0,weights=ww)
        proto_b[j]=np.average(bn[ids],weights=ww)
        vv=np.average(v[ids],axis=0,weights=ww)
        rms=np.sqrt(np.average(np.sum(v[ids]**2,axis=1),weights=ww))
        gains[j]=min(1.6,rms/max(np.linalg.norm(vv),1e-9))
        proto_w[j]*=gains[j]*pool_scale
        proto_b[j]*=gains[j]*pool_scale
        expansion[ids,j]=mu[ids]
    err=sum(mass[i]*np.sum((v[i]-means[labels[i]])**2) for i in range(len(mu)))
    denom=np.sum(mass[:,None]*v*v)
    info=np.array([np.sqrt(err/denom),gains.min(),np.median(gains),gains.max()])
    return proto_w,proto_b,expansion,info

def gram_from_filters(w):
    z=w.reshape(len(w),-1)
    z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-10)
    return .5*np.eye(len(w))+.5*z@z.T
'''
Path("/work/weight_design.py").write_text(helpers)
exec(helpers)
S=np.load("/work/source_weights.npz")
B=np.load("/work/construction_base.npz")
m6=B["m6"]

# A fixed soft-absolute-value affine rule for the unrepresentable dense ReLU.
# Its coefficients depend only on affine weights, norms, and weight-derived offsets.
F=S["fc1_w"]; V=S["fc2_w"]
direction=F@m6+S["fc1_b"]
radius=np.sqrt(np.pi-1)*np.linalg.norm(F*m6[None,:],axis=1)
den=np.sqrt(direction**2+radius**2+1e-12)
gate=.5*(1+direction/den)
intercept=.5*radius**2/den
head=(V*gate[None,:])@F
head_b=S["fc2_b"]+V@(gate*S["fc1_b"]+intercept)
sal6=np.sqrt(np.sum(head**2,axis=0)+.1*S["attn_q"]**2)
sal5=np.sqrt(np.einsum("oiyx,o->i",S["conv6_w"]**2,sal6**2))
sal4=np.sqrt(np.einsum("oiyx,o->i",S["conv5_w"]**2,sal5**2))
r4=np.zeros((96,96,3,3))
for g in range(4):
    r4[g*24:(g+1)*24,g*24:(g+1)*24]=S["conv4_w"][g*24:(g+1)*24]
r4[:,:,1,1]+=np.eye(96)
sal3=np.sqrt(np.einsum("oiyx,o->i",r4**2,sal4**2))
sal2=np.sqrt(np.einsum("oiyx,o->i",S["conv3_w"]**2,sal3**2))
sal1=np.sqrt(np.einsum("oiyx,o->i",S["conv2_w"]**2,sal2**2))

# First layer: camera-calibrated weights, kernel-metric clustering.
w=B["camera_w"]; b=B["camera_b"]; mu=B["m1"]
root=np.linalg.cholesky(B["camera_metric"]+1e-10*np.eye(27))
e=np.c_[(w.reshape(32,-1)/mu[:,None])@root,S["conv1_b"]/mu]
w1,b1,E1,info1=merge(w,b,mu,16,sal1,S["conv1_b"],embed=e,pool_scale=.85)

# Source second layer, with the positive first-layer channel expansion folded in.
w2old=np.einsum("oiyx,ij->ojyx",S["conv2_w"],E1)
w2p=project(w2old,width=.85,size=32)
center2=S["conv2_b"]+dc(w2p,32)@np.ones(16)
e2=embedding(w2p/B["m2"][:,None,None,None],center2/B["m2"],gram_from_filters(w1))
w2,b2,E2,info2=merge(w2p,S["conv2_b"],B["m2"],32,sal2,center2,embed=e2,pool_scale=.80)

# Third layer: replace the dilation by a low-frequency kernel projection.
w3old=np.einsum("oiyx,ij->ojyx",S["conv3_w"],E2)
w3p=project(w3old,dilation=2,width=.95,size=16)
center3=S["conv3_b"]+dc(w3p,16)@np.ones(32)
e3=embedding(w3p/B["m3"][:,None,None,None],center3/B["m3"],gram_from_filters(w2))
w3,b3,E3,info3=merge(w3p,S["conv3_b"],B["m3"],64,sal3,center3,embed=e3)

tail=project(B["tail"],width=1.5,size=8,ridge=.01)
tail=np.einsum("oiyx,ij->ojyx",tail,E3)
sp=spatial_metric(3,3)
tn=np.sqrt(np.einsum("oik,kl,oil->o",tail.reshape(128,64,9),sp,tail.reshape(128,64,9)))
print("Trunk relative kernel errors / min,median,max merge gains")
for n,info in enumerate([info1,info2,info3],1): print(n,np.round(info,4))
print("Tail projected weighted norms",np.round(np.quantile(tn,[0,.25,.5,.75,1]),4))
print("Tail reference / projected norm ratios",
      np.round(np.quantile(B["tail_norm_reference"]/tn,[0,.25,.5,.75,1]),4))
print("Head gate quantiles",np.round(np.quantile(gate,[0,.25,.5,.75,1]),4))
np.savez("/work/compressed_trunk.npz",
         c1_w=w1,c1_b=b1,c2_w=w2,c2_b=b2,c3_w=w3,c3_b=b3,
         E1=E1,E2=E2,E3=E3,tail=tail,tail_norm=tn,
         head=head,head_b=head_b,sal6=sal6)
