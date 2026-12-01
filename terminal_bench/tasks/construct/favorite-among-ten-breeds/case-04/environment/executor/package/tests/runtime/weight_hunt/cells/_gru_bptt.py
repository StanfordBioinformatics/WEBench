"""Manual (no-autograd) BPTT for GRU / SinGRU + per-step Linear readout, MSE loss (torch tensors)."""
import torch


def fwd_bwd(P, tok, ytgt, act='tanh', need_grad=True):
    """Manual BPTT for GRU/SinGRU + per-step linear readout, MSE loss. tok: LongTensor B,T."""
    Wi,Wh,bi,bh,w,b = P['Wi'],P['Wh'],P['bi'],P['bh'],P['w'],P['b']
    B,T = tok.shape; H = Wh.shape[1]
    gi = (Wi.t()[tok] + bi).transpose(0,1).contiguous()   # T,B,3H
    WhT = Wh.t().contiguous()
    h = torch.zeros(B,H, dtype=Wh.dtype)
    hs = torch.empty(T+1,B,H, dtype=Wh.dtype); hs[0]=h
    rz = torch.empty(T,B,2*H, dtype=Wh.dtype); ns = torch.empty(T,B,H, dtype=Wh.dtype)
    ghn = torch.empty(T,B,H, dtype=Wh.dtype); dact=torch.empty(T,B,H, dtype=Wh.dtype)
    for t in range(T):
        gh = torch.addmm(bh, h, WhT)
        g = gi[t]
        s = torch.sigmoid(g[:,:2*H] + gh[:,:2*H]); rz[t]=s
        a = torch.addcmul(g[:,2*H:], s[:,:H], gh[:,2*H:])
        if act=='tanh':
            n = torch.tanh(a)
            if need_grad: dact[t] = 1 - n*n
        else:
            n = torch.sin(a)
            if need_grad: torch.cos(a,out=dact[t])
        ns[t]=n; ghn[t]=gh[:,2*H:]
        h = torch.addcmul(n, s[:,H:], h-n)
        hs[t+1]=h
    Hs = hs[1:]
    y = Hs @ w[0] + b[0]
    if ytgt is None: return y.t()
    err = y - ytgt.t()
    loss = float((err*err).mean())
    if not need_grad: return loss, y.t()
    dy = (2.0/err.numel())*err
    G = {'w': torch.einsum('tb,tbh->h', dy, Hs)[None], 'b': dy.sum().reshape(1)}
    dgh_all = torch.empty(T,B,3*H, dtype=Wh.dtype); dgi_n = torch.empty(T,B,H, dtype=Wh.dtype)
    dh = torch.zeros(B,H, dtype=Wh.dtype)
    w0 = w[0]
    for t in range(T-1,-1,-1):
        dh = torch.addcmul(dh, dy[t][:,None], w0)
        s = rz[t]; r = s[:,:H]; z = s[:,H:]
        dgh = dgh_all[t]
        da = dh*(1-z)*dact[t]
        dgi_n[t] = da
        torch.mul(da, r, out=dgh[:,2*H:])
        dpre = torch.cat([da*ghn[t], dh*(hs[t]-ns[t])],1)*s*(1-s)
        dgh[:,:2*H] = dpre
        dh = torch.addmm(dh*z, dgh, Wh)
    hp = hs[:-1].reshape(-1,H); D = dgh_all.reshape(-1,3*H)
    G['Wh'] = D.t() @ hp; G['bh'] = D.sum(0)
    Dg = torch.cat([dgh_all[:,:,:2*H], dgi_n],2).transpose(0,1).reshape(-1,3*H)   # B*T,3H
    G['bi'] = Dg.sum(0)
    oh = torch.nn.functional.one_hot(tok.reshape(-1), 8).to(Wh.dtype)
    G['Wi'] = Dg.t() @ oh
    return loss, G
