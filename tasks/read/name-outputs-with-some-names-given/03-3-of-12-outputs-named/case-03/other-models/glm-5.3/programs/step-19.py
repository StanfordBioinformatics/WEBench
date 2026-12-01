# WHY: Re-create the 12 breed specs, render 2 probes per breed (head pose + body pose)
# and verify visually via statistics. Saved for EXECUTE.
import sys, pickle, numpy as np
sys.path.insert(0,'/work')
import render as rd

def jitter(base, lo, hi):
    return lambda rng: tuple(np.array(base)*rng.uniform(lo,hi))

SPECS = {
 0: dict(name='am_bulldog', size=0.85, fluff=0.12, ear='drop', ear_len=0.55, tail='drop',
         muzzle_len=0.85, muzzle_w=1.25, head_scale=1.15,
         base=jitter((246,244,240),0.95,1.02), nose=(25,22,20),
         patterns=[('patch_eye',(155,100,58))]),
 1: dict(name='apbt', size=0.80, fl0.0)]
}
