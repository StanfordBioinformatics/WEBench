# WHY: Derive spatial bias-coefficient maps of the affine surrogate and measure the cost of four position carriers.
import numpy as np
d=np.load("/work/source_weights.npz");f=np.load("/work/algebraic_factors.npz")
s=np.load("/work/scale_factors.npz");q=np.load("/work/gram_factors.npz")
p=np.load("/work/compression_paths.npz")

def full4():
    w=np.zeros((96,96,3,3))
    for g in range(4):
        w[24*g:24*(g+1),24*g:24*(g+1)]=d["conv4_w"][24*g:24*(g+1)]
    return w
def bias_map(w,mu,ni,no,stride,pad,dil=1):
    # Coefficients of a channel-centering direction under the padded linear operator.
    out=np.zeros((w.shape[0],no,no))
    for ky in range(w.shape[2]):
        iy=np.arange(no)*stride-pad[0]+ky*dil
        for kx in range(w.shape[3]):
            ix=np.arange(no)*stride-pad[1]+kx*dil
            mask=((iy>=0)&(iy<ni))[:,None]*((ix>=0)&(ix<ni))[None,:]
            out+=np.einsum("oi,i->o",w[:,:,ky,kx],mu)[:,None,None]*mask
    return out-out.mean((1,2),keepdims=True)
def linear_coeff_map(w,v,no,stride,pad,dil=1):
    # A weight product on an existing bias-coefficient map, not an image.
    ni=v.shape[1];out=np.zeros((w.shape[0],no,no))
    for ky in range(w.shape[2]):
        iy=np.arange(no)*stride-pad[0]+ky*dil
        gy=np.where((iy>=0)&(iy<ni))[0]
        for kx in range(w.shape[3]):
            ix=np.arange(no)*stride-pad[1]+kx*dil
            gx=np.where((ix>=0)&(ix<ni))[0]
            sub=v[:,iy[gy][:,None],ix[gx][None,:]]
            out[:,gy[:,None],gx[None,:]]+=np.einsum("oi,iyx->oyx",w[:,:,ky,kx],sub)
    return out-out.mean((1,2),keepdims=True)
def avg2(v):
    c,n,_=v.shape
    return v.reshape(c,n//2,2,n//2,2).mean((2,4))

b2=bias_map(d["conv2_w"],f["mu1"],32,16,2,(2,1))
b3=bias_map(d["conv3_w"],f["mu2"],16,16,1,(2,2),2)
b3+=linear_coeff_map(d["conv3_w"],q["gate2"][:,None,None]*b2,16,1,(2,2),2)
b3=avg2(b3)
v3=q["gate3"][:,None,None]*b3
b4=bias_map(full4(),f["mu3"],8,8,1,(1,1))
b4+=v3+linear_coeff_map(full4(),v3,8,1,(1,1))
v4=q["gate4"][:,None,None]*b4
b5=bias_map(d["conv5_w"],f["mu4"],8,8,1,(0,3))
b5+=linear_coeff_map(d["conv5_w"],v4,8,1,(0,3))
v5=q["gate5"][:,None,None]*b5
b6=bias_map(d["conv6_w"],f["mu5"],8,8,1,(3,0))
b6+=linear_coeff_map(d["conv6_w"],v5,8,1,(3,0))
maps={2:avg2(b2),3:b3,4:b4,5:b5,6:b6}
out={}
for i in range(2,7):
    scale=q["s6"] if i==6 else s[f"s{i}"]
    out[f"pos{i}"]=maps[i].reshape(len(scale),64)/scale[:,None]
    print("stage",i,"normalized spatial-bias rms",np.sqrt(np.mean(out[f"pos{i}"]**2)))
score=np.sum((p["T"]/s["s2"][:,None])**2,axis=0)*np.diag(s["Ct"])
drop=np.argsort(score)[:4]
keep=np.array([j for j in range(128) if j not in drop])
print("removed sampled-filter indices",drop)
print("removed coefficient-energy fraction",score[drop].sum()/score.sum())
out["keep"]=keep;out["drop"]=drop
np.savez("/work/position_factors.npz",**out)
