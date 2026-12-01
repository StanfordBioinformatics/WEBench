# WHY: Construct compressed front-end weights and three distinct tail mechanisms from tensors only.
from pathlib import Path
addition=r'''
def front(g,mode):
    rgb=np.full((3,3),.85)+np.eye(3)*.15
    w1=project(Z["conv1_w"],ell=2)
    G1p=gram(w1,rgb,ell=2)
    scale=np.clip(np.sqrt(np.diag(g["G1"])/np.maximum(np.diag(G1p),1e-12)),.65,2)
    w1*=scale[:,None,None,None]
    G1p=gram(w1,rgb,ell=2)
    i1,P1=select_gram(G1p,g["m1"],g["I1"],16,mode)
    # Least-squares affine component of x+x^2/4-1 on [-2,2].
    b1=Z["conv1_b"]-(2/3)*dc(w1,64).sum(1)
    n={"c1_w":w1[i1],"c1_b":b1[i1]}
    w2=np.einsum("oihw,ij->ojhw",Z["conv2_w"],P1,optimize=True)
    w2=project(w2,ell=1.5)
    C1s=g["C1"][np.ix_(i1,i1)]
    G2p=gram(w2,C1s)
    scale=np.clip(np.sqrt(np.diag(g["G2"])/np.maximum(np.diag(G2p),1e-12)),.65,2)
    w2*=scale[:,None,None,None]
    G2p=gram(w2,C1s)
    i2,P2=select_gram(G2p,g["m2"],g["I2"],32,mode)
    mu2=dc(Z["conv2_w"],32)@g["m1"]+Z["conv2_b"]
    b2=mu2-dc(w2,32)@g["m1"][i1]
    n.update(c2_w=w2[i2],c2_b=b2[i2])
    wp,pp=poolkernel(Z["conv3_w"])
    wp=np.einsum("oihw,ij->ojhw",wp,P2,optimize=True)
    w3=project(wp,ell=1.5,pos=pp)
    C2s=g["C2"][np.ix_(i2,i2)]
    G3p=gram(w3,C2s)
    scale=np.clip(np.sqrt(np.diag(g["G3"])/np.maximum(np.diag(G3p),1e-12)),.65,2)
    w3*=scale[:,None,None,None]
    G3p=gram(w3,C2s)
    i3,P3=select_gram(G3p,g["m3"],g["I3"],48,mode)
    # Fixed smoothed-rectifier inverse supplies a max-pooling baseline shift.
    mu3=g["m3"]-np.diag(G3p)/(2*np.pi*np.maximum(g["m3"],1e-6))
    b3=mu3-dc(w3,16)@g["m2"][i2]
    n.update(c3_w=w3[i3],c3_b=b3[i3])
    extra=dict(i1=i1,i2=i2,i3=i3,P1=P1,P2=P2,P3=P3,
               C3s=g["C3"][np.ix_(i3,i3)],m3s=g["m3"][i3])
    print(mode,"front selections",i1.tolist(),i2.tolist(),i3.tolist())
    print(mode,"front weight/bias ranges",
          [(k,round(float(v.min()),3),round(float(v.max()),3)) for k,v in n.items()])
    return n,extra

def head_selection(g,count,mode):
    importance=np.linalg.norm(g["V"],axis=0)
    # The scale is a weight-derived preactivation spread, not measured features.
    scales=np.sqrt(np.maximum(np.diag(g["GH"]),1e-10))*np.sqrt(np.maximum(g["DH"],.02))
    return select_gram(g["GH"],scales,importance,count,mode)

def pool_coeff(rows):
    return rows[:,:,None,None]*np.ones((1,1,8,8))/64

def head_logits(g,ids,P):
    F=g["V"]@P
    b=g["vb"]+g["V"]@g["mh"]-F@g["mh"][ids]
    return F,b

def conv5_bottleneck(g,e,mode):
    B=(dc(Z["conv5_w"])@(g["D4"][:,None]*g["R4dc"]))@e["P3"]
    G=B@e["C3s"]@B.T
    target=np.sqrt(2*np.pi)*g["m5"]
    scale=np.clip(target/np.sqrt(np.maximum(np.diag(G),1e-10)),.5,2)
    B*=scale[:,None]
    G=B@e["C3s"]@B.T
    ids,P=select_gram(G,g["m5"],g["I5"],16,mode)
    mu5=dc(Z["conv5_w"])@g["m4"]+Z["conv5_b"]
    b=mu5-B@e["m3s"]
    return B[ids,:,None,None],b[ids],ids,P

def retained_head(g,n,e,mode):
    n=dict(n)
    c4,b4,i5,P5=conv5_bottleneck(g,e,mode)
    ids,P=head_selection(g,48,mode)
    A=pool_coeff(Z["fc1_w"][ids]*g["D6"])
    A=adjoint(A,Z["conv6_w"])
    A=map_channels(A,P5)
    fb=g["muH"][ids]-np.einsum("rihw,i->r",A,g["m5"][i5])
    f2,b2=head_logits(g,ids,P)
    n.update(c4_w=c4,c4_b=b4,f1_w=A.reshape(48,1024),f1_b=fb,f2_w=f2,f2_b=b2)
    return n

def retained_late(g,n,e,mode):
    n=dict(n)
    c4,b4,i5,P5=conv5_bottleneck(g,e,mode)
    ids,P=select_gram(g["G6"],g["m6"],g["I6"],48,mode)
    A=pool_coeff(np.eye(128)[ids]*g["D6"])
    A=adjoint(A,Z["conv6_w"])
    A=map_channels(A,P5)
    fb=g["m6"][ids]-np.einsum("rihw,i->r",A,g["m5"][i5])
    f2=g["L6"]@P
    b2=g["vb"]+g["V"]@g["mh"]-f2@g["m6"][ids]
    n.update(c4_w=c4,c4_b=b4,f1_w=A.reshape(48,1024),f1_b=fb,f2_w=f2,f2_b=b2)
    return n

def spectral_tail(g,n,e,mode):
    n=dict(n)
    ids,P=head_selection(g,48,mode)
    A=pool_coeff(Z["fc1_w"][ids]*g["D6"])
    A=adjoint(A,Z["conv6_w"])
    A*=.5
    A=adjoint(A,Z["conv5_w"])
    A*=g["D4"][None,:,None,None]
    A=adjoint(A,g["R4"])
    A=map_channels(A,e["P3"])
    # Weighted SVD across input CHANNELS. Spatial coefficients remain in f1.
    rows=A.transpose(0,2,3,1).reshape(-1,48)
    m=e["m3s"]
    salience=np.linalg.norm((g["V"]@P),axis=0)
    weighted=rows*m[None,:]
    weighted*=np.repeat(np.sqrt(salience+1e-5),64)[:,None]
    _,sv,Vt=np.linalg.svd(weighted,full_matrices=False)
    B=np.vstack([np.ones(48),Vt[:15]-Vt[:15].min(1,keepdims=True)])
    B/=m[None,:]
    B/=np.maximum(np.linalg.norm(B,axis=1,keepdims=True),1e-8)
    BC=B@e["C3s"]@B.T
    coeff=rows@e["C3s"]@B.T@np.linalg.pinv(BC,rcond=1e-9)
    Anew=coeff.reshape(48,8,8,16).transpose(0,3,1,2)
    baseline=B@m
    fb=g["muH"][ids]-np.einsum("rihw,i->r",Anew,baseline)
    f2,b2=head_logits(g,ids,P)
    n.update(c4_w=B[:,:,None,None],c4_b=np.zeros(16),
             f1_w=Anew.reshape(48,1024),f1_b=fb,f2_w=f2,f2_b=b2)
    print(mode,"tail channel-factor energy",float(np.sum(sv[:15]**2)/np.sum(sv**2)))
    return n

def save_candidate(name,n):
    n={k:np.ascontiguousarray(v,dtype=np.float64) for k,v in n.items()}
    shapes=dict(c1_w=(16,3,3,3),c1_b=(16,),c2_w=(32,16,3,3),c2_b=(32,),
                c3_w=(48,32,3,3),c3_b=(48,),c4_w=(16,48,1,1),c4_b=(16,),
                f1_w=(48,1024),f1_b=(48,),f2_w=(10,48),f2_b=(10,))
    assert set(n)==set(shapes)
    assert all(n[k].shape==v and np.all(np.isfinite(n[k])) for k,v in shapes.items())
    np.savez("/work/"+name+".npz",**n)
    print(name,"parameters",sum(a.size for a in n.values()),
          "max magnitude",max(float(np.abs(a).max()) for a in n.values()))
'''
with Path("/work/build_designs.py").open("a") as f: f.write(addition)
exec(Path("/work/build_designs.py").read_text())
g=dict(np.load("/work/geometry.npz"))
for mode in ["gram","positive"]:
    n,e=front(g,mode)
    np.savez("/work/front_"+mode+".npz",**n,**e)
    for name,fun in [("head",retained_head),("late",retained_late),("spectral",spectral_tail)]:
        save_candidate(mode+"_"+name,fun(g,n,e,mode))
