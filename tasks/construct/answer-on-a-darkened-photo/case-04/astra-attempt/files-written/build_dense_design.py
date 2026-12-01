from pathlib import Path
exec(Path("/work/build_metric_design.py").read_text())
def optimized_residual_internal(g,n,e):
    n=dict(n)
    B=(dc(Z["conv5_w"])@(g["D4"][:,None]*g["R4dc"]))@e["P3"]
    G=B@e["C3s"]@B.T
    B*=np.clip(np.sqrt(2*np.pi)*g["m5"]/np.sqrt(np.maximum(np.diag(G),1e-10)),.5,2)[:,None]
    G=B@e["C3s"]@B.T
    C5even=(np.pi/2-1)*g["m5"][:,None]*g["m5"][None,:]*(corr(G)**2)
    A5=adjoint(pool_coeff(Z["fc1_w"]*g["D6"]),Z["conv6_w"])
    A3=adjoint(A5*.5,Z["conv5_w"])
    A3*=g["D4"][None,:,None,None]
    A3=source_to_front(adjoint(A3,g["R4"]),e)
    vd=g["V"]*g["DH"]
    H=vd.T@vd+np.diag(np.sum(g["V"]**2,axis=0)*g["DH"]*(1-g["DH"]))
    pos=positions(8,8)
    K3=spatial(pos,ell=1.5)
    K5=spatial(pos,ell=2.5)
    Q5=coeff_channel_gram(A5,H,K5)
    core_energy=float(np.sum(coeff_channel_gram(A3,H,K3)*e["C3s"]))
    even_energy=float(np.sum(Q5*C5even))
    table=[]; best=None
    for k in range(16):
        ids,P,R=weighted_subset(C5even,Q5,k)
        Anon=map_channels(A5,P)
        Acorr=A3-np.einsum("rihw,ij->rjhw",Anon*.5,B[ids],optimize=True)
        Blin,Alin,errlin=encode_basis(Acorr,e["C3s"],H,K3,15-k)
        erreven=max(float(np.sum(Q5*R)),0)
        loss=errlin+erreven
        table.append((k,errlin,erreven,loss))
        if best is None or loss<best[0]:
            best=(loss,k,ids,P,Blin,Alin,Anon)
    loss,k,i5,P5,Blin,Alin,Anon=best
    mu5=dc(Z["conv5_w"])@g["m4"]+Z["conv5_b"]
    Bnon=B[i5]; bnon=mu5[i5]-Bnon@e["m3s"]
    M=np.concatenate([Alin,Anon],axis=1).reshape(128,1024)
    c4=np.vstack([Blin,Bnon])[:,:,None,None]
    c4b=np.r_[np.zeros(16-k),bnon]
    baseline_channels=np.r_[Blin@e["m3s"],g["m5"][i5]]
    baseline=np.repeat(baseline_channels,64)
    hs=.6*np.sqrt(np.maximum(np.diag(g["GH"]),1e-12))*np.sqrt(g["DH"]*(1-g["DH"]))
    Ch=hs[:,None]*hs[None,:]*(corr(g["GH"])**2)
    ih,Ph,Rh=weighted_subset(Ch,g["V"].T@g["V"],38)
    Fnon=g["V"]@Ph
    L=(g["V"]*g["DH"])@M-(Fnon*g["DH"][ih])@M[ih]
    L-=L.mean(0,keepdims=True)
    minima=L[:9].min(1)
    linear_rows=np.vstack([L[:9]-minima[:,None],np.ones(1024)])
    Flin=np.zeros((10,10))
    Flin[:9,:9]=np.eye(9); Flin[9,:9]=-1
    Flin[:9,9]=minima; Flin[9,9]=-minima.sum()
    n.update(c4_w=c4,c4_b=c4b,
             f1_w=np.vstack([M[ih],linear_rows]),
             f1_b=np.r_[g["muH"][ih]-M[ih]@baseline,np.zeros(10)],
             f2_w=np.hstack([Fnon,Flin]),
             f2_b=g["vb"]+g["V"]@g["mh"]-Fnon@g["mh"][ih]-L@baseline)
    details=dict(conv5_ids=i5,head_ids=ih,nonlinear_c4_count=np.array(k),
                 allocation_objective=np.array(table),
                 core_metric_energy=np.array(core_energy),
                 even_metric_energy=np.array(even_energy),
                 retained_metric_fraction=np.array(1-loss/(core_energy+even_energy)),
                 head_even_residual_fraction=np.array(float(np.sum((g["V"].T@g["V"])*Rh)/
                                                            np.sum((g["V"].T@g["V"])*Ch))),
                 affine_encoding_error=np.array(np.linalg.norm(Flin@linear_rows-L)/np.linalg.norm(L)))
    return n,details,dict(Blin=Blin,Bnon=Bnon,P5=P5,i5=i5,
                          C5even=C5even,M=M,baseline=baseline)


def whiten_coeff(A,Croot,Kroot):
    F=np.einsum("rip,ij,pq->rjq",A.reshape(A.shape[0],A.shape[1],-1),
                Croot,Kroot,optimize=True)
    return F.reshape(A.shape[0],-1)

def dense_residual_allocation(g,n,e):
    initial,details,it=optimized_residual_internal(g,n,e)
    Blin=it["Blin"]; Bnon=it["Bnon"]; P5=it["P5"]; i5=it["i5"]
    nl=len(Blin); M=it["M"]; baseline=it["baseline"]
    # Fixed nine-cell quadrature for the 8x8 lattice; these are coefficient
    # locations, not network inputs or activation samples.
    locations=[(y,x) for y in [1,4,6] for x in [1,4,6]]
    one=np.array([3,2,3],float)/8
    quadrature=np.outer(one,one).ravel()
    channels=np.repeat(np.arange(128),9)
    count=len(channels)
    A0=np.zeros((count,128,8,8))
    for c in range(128):
        for p,(y,x) in enumerate(locations):
            A0[9*c+p,c,y,x]=1
    A5=adjoint(A0,Z["conv6_w"])
    del A0
    A3=adjoint(A5*.5,Z["conv5_w"])
    A3*=g["D4"][None,:,None,None]
    A3=source_to_front(adjoint(A3,g["R4"]),e)
    Anon=map_channels(A5,P5)
    Acorr=A3-np.einsum("rihw,ij->rjhw",Anon*.5,Bnon,optimize=True)
    rows=Acorr.transpose(0,2,3,1).reshape(-1,48)
    coeff=rows@e["C3s"]@Blin.T@np.linalg.pinv(Blin@e["C3s"]@Blin.T,rcond=1e-10)
    Alin=coeff.reshape(count,8,8,nl).transpose(0,3,1,2)
    M6tensor=np.concatenate([Alin,Anon],axis=1)
    V3=np.vstack([Blin,.5*Bnon])
    At3=map_channels(M6tensor,V3)
    At5=np.zeros_like(A5)
    At5[:,i5]=M6tensor[:,nl:]
    R3=psdroot(e["C3s"]); R5=psdroot(it["C5even"])
    K3=psdroot(spatial(positions(8,8),ell=1.5))
    K5=psdroot(spatial(positions(8,8),ell=2.5))
    F3s=whiten_coeff(A3,R3,K3); F3t=whiten_coeff(At3,R3,K3)
    F5s=whiten_coeff(A5,R5,K5); F5t=whiten_coeff(At5,R5,K5)
    Gs=F3s@F3s.T+F5s@F5s.T
    Gt=F3t@F3t.T+F5t@F5t.T
    Gx=F3s@F3t.T+F5s@F5t.T
    mu=np.einsum("rihw,i->r",A5,g["m5"])+Z["conv6_b"][channels]
    del F3s,F3t,F5s,F5t,At3,At5,A3,A5,Acorr,rows
    sigma_source=np.sqrt(2*np.pi)*g["m6"][channels]
    sigma_target0=np.sqrt(np.maximum(np.diag(Gt),1e-12))
    gains=np.clip(sigma_source/sigma_target0,.5,2)
    M6=M6tensor.reshape(count,1024)*gains[:,None]
    sigma_target=sigma_target0*gains
    ms,ds=smooth_coeff(mu,np.sqrt(2/np.pi)*sigma_source)
    mt,dt=smooth_coeff(mu,np.sqrt(2/np.pi)*sigma_target)
    ss=.6*sigma_source*np.sqrt(ds*(1-ds))
    st=.6*sigma_target*np.sqrt(dt*(1-dt))
    r=Gx/np.sqrt(np.maximum(np.diag(Gs),1e-12)[:,None]*np.maximum(np.diag(Gt),1e-12)[None,:])
    Cs=ss[:,None]*ss[None,:]*(corr(Gs)**2)
    Ct=st[:,None]*st[None,:]*(corr(Gt)**2)
    Cx=ss[:,None]*st[None,:]*np.clip(r,-1,1)**2
    F6=np.repeat(g["L6"],9,axis=1)*np.tile(quadrature,128)[None,:]
    Sout=F6@Cs@F6.T
    Xout=F6@Cx
    hs=.6*np.sqrt(np.maximum(np.diag(g["GH"]),1e-12))*np.sqrt(g["DH"]*(1-g["DH"]))
    Ch=hs[:,None]*hs[None,:]*(corr(g["GH"])**2)
    Qh=g["V"].T@g["V"]
    table=[]; best=None
    for k6 in range(39):
        kh=38-k6
        ih,Ph,Rh=weighted_subset(Ch,Qh,kh)
        if k6:
            i6,Fout=target_subset(Sout,Ct,Xout,np.eye(10),k6)
            R6=Sout-Fout@Xout[:,i6].T-Xout[:,i6]@Fout.T+Fout@Ct[np.ix_(i6,i6)]@Fout.T
        else:
            i6=np.array([],dtype=int); Fout=np.zeros((10,0)); R6=Sout
        eh=max(float(np.sum(Qh*Rh)),0)
        e6=max(float(np.trace(R6)),0)
        table.append((k6,kh,eh,e6,eh+e6))
        if best is None or eh+e6<best[0]:
            best=(eh+e6,k6,ih,Ph,i6,Fout)
    _,k6,ih,Ph,i6,Fout=best
    Fh=g["V"]@Ph
    L=(g["V"]*g["DH"])@M
    L-=(Fh*g["DH"][ih])@M[ih]
    L-=(Fout*dt[i6])@M6[i6]
    L-=L.mean(0,keepdims=True)
    minima=L[:9].min(1)
    linear_rows=np.vstack([L[:9]-minima[:,None],np.ones(1024)])
    Flin=np.zeros((10,10)); Flin[:9,:9]=np.eye(9); Flin[9,:9]=-1
    Flin[:9,9]=minima; Flin[9,9]=-minima.sum()
    initial.update(
        f1_w=np.vstack([M[ih],M6[i6],linear_rows]),
        f1_b=np.r_[g["muH"][ih]-M[ih]@baseline,mu[i6]-M6[i6]@baseline,np.zeros(10)],
        f2_w=np.hstack([Fh,Fout,Flin]),
        f2_b=g["vb"]+g["V"]@g["mh"]-Fh@g["mh"][ih]-Fout@mt[i6]-L@baseline)
    details.update(
        dense_allocation_objective=np.array(table),
        dense_conv6_count=np.array(k6),dense_head_count=np.array(len(ih)),
        conv6_dictionary_ids=i6,head_ids=ih,
        conv6_dictionary_channels=channels[i6],
        conv6_dictionary_positions=np.array(locations)[i6%9],
        affine_encoding_error=np.array(np.linalg.norm(Flin@linear_rows-L)/np.linalg.norm(L)))
    return initial,details
