# WHY: Avoid lambdas (pickle issue): use fixed base colors with random light scaling
# already in render. Render 12 head-pose calibration probes and verify.
import sys, pickle, numpy as np, os
sys.path.insert(0,'/work')
import render as rd

SPECS = {
 0: dict(name='am_bulldog', size=0.85, fluff=0.12, ear='drop', ear_len=0.55, tail='drop',
    muzzle_len=0.85, muzzle_w=1.25, head_scale=1.15, base=(246,244,240), nose=(25,22,20),
    patterns=[('patch_eye',(155,100,58))]),
 1: dict(name='apbt', size=0.80, fluff=0.08, ear='drop', ear_len=0.55, tail='drop',
    muzzle_len=1.0, muzzle_w=1.05, head_scale=1.1, base=(172,122,78), nose=(28,24,22),
    patterns=[('white_chest',(246,244,240))]),
 2: dict(name='beagle', size=0.72, flings=0, fluff=0.18, ear='drop', ear_len=1.25, tail='drop',
    muzzle_len=1.0, muzzle_w=0.9, base=(244,242,238), nose=(30,26,23),
    patterns=[('saddle',(48,45,44)),('cap',(48,45,44)),('tan_points',(168,112,58)),
              ('blaze',(248,246,242)),('white_chest',(248,246,242)),('white_paws',(248,246,242))]),
 3: dict(name='birman', size=0.60, fluff=0.4, ear='cat', tail='drop', muzzle_len=0.95,
    muzzle_w=0.95, base=(238,228,208), nose=(150,120,110), eye='cat',
    patterns=[('mask',(88,72,58)),('gloves',(250,250,248))]),
 4: dict(name='eng_setter', size=0 parameter', fluff=0.55, ear='drop', ear_len=1.3, tail='drop',
    muzzle_len=1.1, muzzle_w=0.21', patterns=[('ticking',(205,122,60)),('ears',(212,138,72))]),
 5: dict(name='havanese', size=0.55, fluff=0.75, ear='drop', ear_len=0.9, tail='drop',
    muzzle_len=0.9, muzzle_w=0.9, base=(240,232,214), nose=(35,30,28), patterns=[]),
 6: dict(name='pomeranian', size=0.40, fluff=0.85, ear='tri', tail='curl', muzzle_len=0.8,
    muzzle_w=0.75, head_scale=1.1, base=(230,158,86), nose=(28,24,22),
    patterns=[('cap',(222,148,74))]),
 7: types-placeholder
}
