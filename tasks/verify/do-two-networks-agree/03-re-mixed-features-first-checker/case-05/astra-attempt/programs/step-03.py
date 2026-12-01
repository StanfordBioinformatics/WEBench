# WHY: Independently verify every certificate claim with exact rational affine
# algebra and whole-box bounds, then save the verified answer. No input is evaluated.
import numpy as np
import math
from fractions import Fraction
from pathlib import Path

source = r'''
import numpy as np
import math
from fractions import Fraction

def dyadic_array(a):
    a = np.asarray(a)
    rr = [float(v).as_integer_ratio() for v in a.flat]
    den = max(d for n,d in rr)
    ints = np.array([n*(den//d) for n,d in rr], dtype=object).reshape(a.shape)
    return ints, den

def exact_product(a, b):
    m = max((abs(int(v)) for v in a.flat), default=0)
    n = max((abs(int(v)) for v in b.flat), default=0)
    if m*n*a.shape[1] < 2**63:
        return (a.astype(np.int64) @ b.astype(np.int64)).astype(object)
    return a @ b

def affine(W, b, H, hd):
    wi, wd = dyadic_array(W)
    bi, bd = dyadic_array(b)
    p = exact_product(wi,H)
    pd = wd*hd
    den = math.lcm(pd,bd)
    p *= den//pd
    p[:,-1] += bi*(den//bd)
    return p, den

def interval(row, den, bounds):
    lo = hi = Fraction(int(row[-1]),den)
    for a,(l,u) in zip(row[:-1], bounds):
        a = int(a)
        if a > 0:
            lo += a*l/den
            hi += a*u/den
        elif a < 0:
            lo += a*u/den
            hi += a*l/den
    return lo, hi

def verify(W, c):
    assert set(c) == {"verdict","x","a_kind","a_group","a_scale",
                     "b_kind","b_group","b_scale"}
    assert c["verdict"].shape == (1,) and c["verdict"][0] == 1.
    assert c["x"].shape == (16,) and np.all(np.abs(c["x"])<=1)
    for k,v in c.items():
        assert v.dtype == np.float64 and np.isfinite(v).all()
    for n in "ab":
        for suffix in ["kind","group","scale"]:
            assert c[n+"_"+suffix].shape == (3,256)
        k,g,s = (c[n+"_"+t] for t in ["kind","group","scale"])
        assert np.isin(k,[0.,1.,2.]).all()
        assert np.equal(g,np.floor(g)).all() and (g>=0).all() and (g<=511).all()
        assert (s>=1e-12).all() and (s<=1e12).all()
    nv = 16
    bounds = [(Fraction(-1),Fraction(1)) for _ in range(nv)]
    h0 = np.zeros((16,17), dtype=object)
    h0[:,:16] = np.eye(16,dtype=int)
    H = {n:(h0.copy(),1) for n in "AB"}
    matches = 0
    total_stable = 0
    for layer in range(1,4):
        ids = sorted(set(
            int(c[n.lower()+"_group"][layer-1,i])
            for n in "AB" for i in range(256)
            if c[n.lower()+"_kind"][layer-1,i] == 2
        ))
        positions = {k:nv+j for j,k in enumerate(ids)}
        reps = {}
        new_bounds = {}
        new_H = {}
        margins = []
        for n in "AB":
            p,pd = affine(W[n+"_W"+str(layer)],W[n+"_b"+str(layer)],*H[n])
            kd = c[n.lower()+"_kind"][layer-1]
            gp = c[n.lower()+"_group"][layer-1]
            sc = c[n.lower()+"_scale"][layer-1]
            ns = nv+len(ids)
            sd = max(float(s).as_integer_ratio()[1] for s in sc)
            hd = math.lcm(pd,sd)
            hh = np.zeros((256,ns+1),dtype=object)
            for i in range(256):
                kind = int(kd[i])
                lo,hi = interval(p[i],pd,bounds)
                if kind == 0:
                    assert hi <= 0, (n,layer,i,"inactive",hi)
                    margins.append(-hi)
                    total_stable += 1
                elif kind == 1:
                    assert lo >= 0, (n,layer,i,"active",lo)
                    hh[i,:nv] = p[i,:nv]*(hd//pd)
                    hh[i,-1] = p[i,-1]*(hd//pd)
                    margins.append(lo)
                    total_stable += 1
                else:
                    k = int(gp[i])
                    sn,sd = float(sc[i]).as_integer_ratio()
                    rr,rd = p[i]*sd,pd*sn
                    if k in reps:
                        r0,d0 = reps[k]
                        assert np.equal(rr*d0,r0*rd).all(), (n,layer,i,k,"group mismatch")
                        matches += 1
                    else:
                        reps[k] = rr,rd
                        _,ub = interval(rr,rd,bounds)
                        new_bounds[k] = (Fraction(0),max(Fraction(0),ub))
                    hh[i,positions[k]] = sn*(hd//sd)
            new_H[n] = hh,hd
        assert set(reps) == set(ids)
        bounds += [new_bounds[k] for k in ids]
        nv += len(ids)
        H = new_H
        print("Exact layer",layer,":",len(ids),"groups;",
              "minimum stable-unit margin",min(margins))
    ya, da = affine(W["A_W4"],W["A_b4"],*H["A"])
    yb, db = affine(W["B_W4"],W["B_b4"],*H["B"])
    assert np.equal(ya*db,yb*da).all(), "output expressions differ"
    print("PASS: all",total_stable,"stable-unit claims,",matches,
          "non-first group memberships, and output equality are exact.")
    print("Final output expression has",np.count_nonzero(ya),"nonzero terms.")
'''
Path("/work/verify_exact.py").write_text(source)
exec(source)
with np.load("/work/weights_copy.npz") as z:
    wd = dict(z)
with np.load("/work/certificate_candidate.npz") as z:
    cert = dict(z)
verify(wd,cert)
np.savez("/work/answer.npz", **cert)
print("Saved /work/answer.npz")
