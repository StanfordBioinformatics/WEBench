"""Layer-wise pruned activation-region enumeration in the participant tensor language (hard tier, level 5).

Brute force over all 2^(w1+w2+w3) activation patterns of a three-hidden-layer 2-D ReLU network exceeds the
interpreter's row and memory limits. This recipe refines regions one layer at a time: every surviving region
(slot) is split by the next layer's 2^w sign patterns, each candidate's polygon is tested for positive area
(feasible vertices of its constraint lines, then a strict-interior test of their centroid), and surviving
candidates are compacted into a fixed number of slots with a one-hot placement matrix. The final layer's
candidates are not compacted; their feasible vertices and interior centroids certify the read-out.
"""
from __future__ import annotations

import itertools

BOX = (("1", "-1", "0", "0"), ("0", "0", "1", "-1"), ("1", "1", "1", "1"))


def _pairs(m):
    return list(itertools.combinations(range(m), 2))


def region_lets(spec, slots, prefix="s", tag="source"):
    """lets ending with, for the LAST layer's candidates: {b}cx,{b}cy,{b}cr (constraints), {b}px,{b}py (vertices),
    {b}feas (feasible vertices), {b}valid (positive-area regions), {b}gx,{b}gy (interior centroids) and
    {b}hx,{b}hy,{b}hc (last-layer post-activation affine maps). Returns (lets, final rows, final pairs, b)."""
    widths = spec["widths"]
    a = f"{prefix}0"
    let = [[f"{a}Sx", "np.array([[1.,0.]])"], [f"{a}Sy", "np.array([[0.,1.]])"], [f"{a}Sc", "np.array([[0.,0.]])"],
           [f"{a}Scx", "np.array([[1.,-1.,0.,0.]])"], [f"{a}Scy", "np.array([[0.,0.,1.,-1.]])"],
           [f"{a}Scr", "np.array([[1.,1.,1.,1.]])"], [f"{a}Sv", "np.array([1.])"]]
    K, m = 1, 4
    final = None
    for i, w in enumerate(widths, 1):
        P = 2**w
        R = K*P
        m_new = m+w
        pairs = _pairs(m_new)
        pc = len(pairs)
        b = f"{prefix}{i}"
        bits = f"((np.arange({P})[:,None]//(2**np.arange({w})[None,:]))%2)"
        let += [[f"{b}zx", f"np.repeat({a}Sx@source['{tag}_W{i}'],{P},axis=0)"],
                [f"{b}zy", f"np.repeat({a}Sy@source['{tag}_W{i}'],{P},axis=0)"],
                [f"{b}zc", f"np.repeat({a}Sc@source['{tag}_W{i}']+source['{tag}_b{i}'][None,:],{P},axis=0)"],
                [f"{b}bits", f"np.tile({bits},({K},1))"],
                [f"{b}cx", f"np.concatenate((np.repeat({a}Scx,{P},axis=0),{b}zx*(1-2*{b}bits)),axis=1)"],
                [f"{b}cy", f"np.concatenate((np.repeat({a}Scy,{P},axis=0),{b}zy*(1-2*{b}bits)),axis=1)"],
                [f"{b}cr", f"np.concatenate((np.repeat({a}Scr,{P},axis=0),-{b}zc*(1-2*{b}bits)),axis=1)"],
                [f"{b}su", f"1.0*(np.array({[q[0] for q in pairs]!r})[:,None]==np.arange({m_new})[None,:])"],
                [f"{b}sv", f"1.0*(np.array({[q[1] for q in pairs]!r})[:,None]==np.arange({m_new})[None,:])"],
                [f"{b}ux", f"{b}cx@np.transpose({b}su)"], [f"{b}uy", f"{b}cy@np.transpose({b}su)"],
                [f"{b}ur", f"{b}cr@np.transpose({b}su)"], [f"{b}vx", f"{b}cx@np.transpose({b}sv)"],
                [f"{b}vy", f"{b}cy@np.transpose({b}sv)"], [f"{b}vr", f"{b}cr@np.transpose({b}sv)"],
                [f"{b}det", f"{b}ux*{b}vy-{b}uy*{b}vx"], [f"{b}safe", f"np.where(np.abs({b}det)>1e-12,{b}det,1)"],
                [f"{b}px", f"({b}ur*{b}vy-{b}uy*{b}vr)/{b}safe"], [f"{b}py", f"({b}ux*{b}vr-{b}ur*{b}vx)/{b}safe"]]
        feas = f"1.0*(np.abs({b}det)>1e-12)" + "".join(
            f"*({b}cx[:,{j}:{j+1}]*{b}px+{b}cy[:,{j}:{j+1}]*{b}py<={b}cr[:,{j}:{j+1}]+1e-9)" for j in range(m_new))
        inside = "*".join(f"({b}cx[:,{j}]*{b}gx+{b}cy[:,{j}]*{b}gy<={b}cr[:,{j}]-1e-9)" for j in range(m_new))
        let += [[f"{b}feas", feas], [f"{b}cnt", f"np.sum({b}feas,axis=1)"],
                [f"{b}gx", f"np.sum({b}feas*{b}px,axis=1)/np.maximum({b}cnt,1)"],
                [f"{b}gy", f"np.sum({b}feas*{b}py,axis=1)/np.maximum({b}cnt,1)"],
                [f"{b}valid", f"1.0*(np.repeat({a}Sv,{P},axis=0)*({b}cnt>0)*{inside})"],
                [f"{b}hx", f"{b}zx*{b}bits"], [f"{b}hy", f"{b}zy*{b}bits"], [f"{b}hc", f"{b}zc*{b}bits"]]
        if i < len(widths):
            Kn = slots[i-1]
            let += [[f"{b}vb", f"np.reshape({b}valid,({K},{P}))"],
                    [f"{b}within", f"{b}vb@(1.0*(np.arange({P})[:,None]<=np.arange({P})[None,:]))"],
                    [f"{b}offset", f"np.reshape(np.reshape(np.sum({b}vb,axis=1),(1,{K}))@(1.0*(np.arange({K})[:,None]<np.arange({K})[None,:])),({K},))"],
                    [f"{b}pos", f"np.reshape({b}offset[:,None]+{b}within-1,({R},))"],
                    [f"{b}place", f"{b}valid[:,None]*({b}pos[:,None]==np.arange({Kn})[None,:])"],
                    [f"{b}Sx", f"np.transpose({b}place)@{b}hx"], [f"{b}Sy", f"np.transpose({b}place)@{b}hy"],
                    [f"{b}Sc", f"np.transpose({b}place)@{b}hc"],
                    [f"{b}Scx", f"np.transpose({b}place)@{b}cx"], [f"{b}Scy", f"np.transpose({b}place)@{b}cy"],
                    [f"{b}Scr", f"np.transpose({b}place)@{b}cr"],
                    [f"{b}Sv", f"np.reshape(np.transpose({b}place)@np.reshape({b}valid,({R},1)),({Kn},))"]]
            a, K, m = b, Kn, m_new
        else:
            final = (b, R, pc)
    b, R, pc = final
    return let, R, pc, b


def max_recipe(spec, slots, tag="source"):
    """Global maximum and a witness of a 2-D ReLU stack with skip, by pruned region enumeration."""
    let, R, pc, b = region_lets(spec, slots, tag=tag)
    let += [["ox", f"np.reshape({b}hx@source['{tag}_Wo'],({R},))+source['{tag}_skip'][0,0]"],
            ["oy", f"np.reshape({b}hy@source['{tag}_Wo'],({R},))+source['{tag}_skip'][1,0]"],
            ["oc", f"np.reshape({b}hc@source['{tag}_Wo'],({R},))+source['{tag}_bo'][0]"],
            ["use", f"{b}feas*({b}valid[:,None]>0)"],
            ["vals", f"np.where(use>0,ox[:,None]*{b}px+oy[:,None]*{b}py+oc[:,None],-1e9)"],
            ["best", "np.max(vals)"], ["hit", "(vals>=best)*(use>0)"],
            ["rows", "np.sum(hit,axis=1)>0"],
            ["ri", f"np.min(np.where(rows,np.arange({R}),{R}))"], ["rp", f"rows*(np.arange({R})==ri)"],
            ["cols", "np.sum(hit*rp[:,None],axis=0)>0"],
            ["ci", f"np.min(np.where(cols,np.arange({pc}),{pc}))"], ["cp", f"cols*(np.arange({pc})==ci)"],
            ["pick", "rp[:,None]*cp[None,:]"]]
    return let, {"maximum": "np.reshape(best,(1,))",
                 "witness": f"np.array([np.sum(pick*{b}px),np.sum(pick*{b}py)])"}


def region_stat_recipe(spec, slots, stat, tag="source"):
    """lipschitz: max gradient norm over positive-area regions; monotone: min d/dx1. Witness = region centroid."""
    let, R, pc, b = region_lets(spec, slots, tag=tag)
    let += [["ox", f"np.reshape({b}hx@source['{tag}_Wo'],({R},))+source['{tag}_skip'][0,0]"],
            ["oy", f"np.reshape({b}hy@source['{tag}_Wo'],({R},))+source['{tag}_skip'][1,0]"],
            ["ok", f"{b}valid>0"]]
    if stat == "lipschitz":
        let += [["q", "np.where(ok,np.sqrt(ox**2+oy**2),-1)"], ["best", "np.max(q)"], ["win", "ok*(q>=best-1e-12)"]]
    else:
        let += [["q", "np.where(ok,ox,1e9)"], ["best", "np.min(q)"], ["win", "ok*(q<=best+1e-12)"]]
    let += [["wi", f"np.min(np.where(win,np.arange({R}),{R}))"], ["wp", f"win*(np.arange({R})==wi)"],
            ["wx", f"np.sum(wp*{b}gx)"], ["wy", f"np.sum(wp*{b}gy)"]]
    if stat == "lipschitz":
        return let, {"lipschitz": "np.reshape(best,(1,))", "witness": "np.array([wx,wy])"}
    return let, {"monotone": "np.reshape(1.0*(best>=-1e-9),(1,))", "min_slope": "np.reshape(best,(1,))",
                 "witness": "np.array([wx,wy])"}
