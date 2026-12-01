
import numpy as np
from scipy.ndimage import gaussian_filter

def rowsnorm(x):
    return np.sqrt(np.sum(x.reshape(len(x),-1)**2,axis=1))

def ward_channels(weight,bias,feature,salience,k):
    # Positive channel rescaling followed by weighted Ward clustering.
    n=np.linalg.norm(feature,axis=1)
    n=np.maximum(n,1e-12)
    x=feature/n[:,None]
    s=np.maximum((n*salience)**2,1e-15)
    groups=[[i] for i in range(len(x))]
    centers=x.copy()
    masses=s.copy()
    while len(groups)>k:
        dd=np.maximum(np.sum(centers**2,1)[:,None]+np.sum(centers**2,1)[None,:]-2*centers@centers.T,0)
        cost=dd*masses[:,None]*masses[None,:]/(masses[:,None]+masses[None,:])
        np.fill_diagonal(cost,np.inf)
        i,j=np.unravel_index(np.argmin(cost),cost.shape)
        if i>j:i,j=j,i
        centers[i]=(masses[i]*centers[i]+masses[j]*centers[j])/(masses[i]+masses[j])
        masses[i]+=masses[j]
        groups[i]+=groups[j]
        centers=np.delete(centers,j,axis=0)
        masses=np.delete(masses,j)
        del groups[j]
    U=np.zeros((len(x),k)); M=np.zeros((k,len(x)))
    for j,g in enumerate(groups):
        g=np.array(g)
        M[j,g]=s[g]/np.sum(s[g])/n[g]
        U[g,j]=n[g]
    # Normalize centroid in the same coefficient metric; preserve member scale.
    q=np.linalg.norm(M@feature,axis=1)
    M/=q[:,None]
    wo=(M@weight.reshape(len(weight),-1)).reshape((k,)+weight.shape[1:])
    bo=M@bias
    approximated=U@(M@feature)
    rel=np.sqrt(np.sum(((feature-approximated)*salience[:,None])**2)/np.sum((feature*salience[:,None])**2))
    return wo,bo,U,M,groups,rel

def compress_input(w,U):
    return np.einsum('oihw,ij->ojhw',w,U,optimize=True)

def early_feature(w,b,sigma,channel_root=None):
    sm=gaussian_filter(w,(0,0,sigma,sigma))
    if channel_root is not None:
        sm=np.einsum('oihw,ij->ojhw',sm,channel_root,optimize=True)
    return np.concatenate([sm.reshape(len(w),-1), .2*w.reshape(len(w),-1),b[:,None]],axis=1)


def correction_selection(features, outgoing, kmax):
    # Comparison of weight-based bounds for omitting or proportionally replacing a ReLU.
    sq=np.sum(features**2,1)
    dot=features@features.T
    scale=np.maximum(dot,0)/np.maximum(sq[None,:],1e-30)
    err=np.maximum(sq[:,None]-np.maximum(dot,0)**2/np.maximum(sq[None,:],1e-30),0)
    cost=np.sum(np.maximum(features,0)**2,1)
    importance=np.sum(outgoing**2,axis=0)
    selected=[]; snapshots={}
    for k in range(kmax):
        gain=((cost[:,None]-np.minimum(cost[:,None],err))*importance[:,None]).sum(0)
        gain[selected]=-np.inf
        j=int(np.argmax(gain)); selected.append(j)
        cost=np.minimum(cost,err[:,j])
        snapshots[k+1]=(list(selected),float(cost@importance))
    return snapshots,err,scale

def correction_unmerge(features, selected, err, scale):
    drop=np.sum(np.maximum(features,0)**2,1)
    sub=err[:,selected]
    j=np.argmin(sub,axis=1)
    U=np.zeros((len(features),len(selected)))
    for i in range(len(features)):
        if sub[i,j[i]]<drop[i]:
            U[i,j[i]]=scale[i,selected[j[i]]]
    for j,i in enumerate(selected):
        U[i,:]=0;U[i,j]=1
    return U
