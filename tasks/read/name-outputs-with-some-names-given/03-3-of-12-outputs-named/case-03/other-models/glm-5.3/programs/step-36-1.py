# WHY: Write improved breed specs (breeds' appearance knowledge) for the improved renderer,
# render 12 head probes, verify visually, save for EXECUTE.
import sys, json, numpy as np
sys.path.insert(0,'/work')
import render2 as rd

S = {}
S["am_bulldog"]=dict(head_size=1.15,head_h=1.0,fluff=0.12,ear="drop",ear_len=0.5,base=[246,244,240],nose=[25,22,20],muzzle_len=0.8,muzzle_w=1.3,patterns=[["patch_eye",[158,103,60]],["beard",[244,240,235]]])
S["apbt"]=dict(head_size=1.05,head_h=1.0,fluff=0.08,ear="drop",ear_len=0.55,base=[174,124,80],nose=[28,24,22],muzzle_len=1.0,muzzle_w=1.05,patterns=[["blaze",[247,245,241]]])
S["beagle"]=dict(head_size=0.95,head_h=1.0,fluff=0.18,ear="drop",ear_len=1.3,base=[243,241,237],nose=[30,26,23],muzzle_len=1.05,muzzle_w=0.95,patterns=[["cap",[48,45,44]],["cheeks",[168,112,58]],["beard",[246,244,240]]])
S["birman"]=dict(head_size=0.95,head_h=1.0,fluff=0.4,ear="cat",base=[238,228,208],nose=[150,120,110],eye="cat",muzzle_len=0.95,muzzle_w=0.95,patterns=[["mask",[90,73,59]]])
S["eng_setter"]=dict(head_size=1.0,head_h=1.0,fluff=0.55,ear="drop",ear_len=1.35,base=[248,246,242],nose=[30,26,23],muzzle_len=1.15,muzzle_w=0.9,patterns=[["ticking",[205,122,60]],["cheeks",[212,138,72]]])
S["havanese"]=dict(head_size=0.9,head_h=1.0,fluff=0.75,ear="drop",ear_len=0.9,base=[240,232,214],nose=[35,30,28],muzzle_len=0.9,muzzle_w=0.9,patterns=[])
S["pomeranian"]=dict(head_size=0.8,head_h=1.0,fluff=0.85,ear="tri",base=[230,158,86],nose=[28,24,22],muzzle_len=0.8,muzzle_w=0.75,patterns=[["cap",[222,148,74]]])
S["ragdoll"]=dict(head_size=1.0,head_h=1.0,fluff=0.55,ear="cat",base=[244,239,231],nose=[170,140,130],eye="cat",muzzle_len=1.0,muzzle_w=1.0,patterns=[["mask",[113,91,73]],["blaze",[250,250,248]]])
S["saint"]=dict(head_size=1.25,head_h=1.0,fluff=0.25,ear="drop",ear_len=0.85,base=[251,250,247],nose=[30,26,24],muzzle_len=0.95,muzzle_w=1.3,patterns=[["patch_eye",[165,68,50]],["cheeks",[165,68,50]]])
S["shiba"]=dict(head_size=0.9,head_h=1.0,fluff=0.35,ear="tri",base=[212,130,60],nose=[30,26,23],muzzle_len=0.95,muzzle_w=0.9,parkings=0,patterns=[["urajiro",[247,240,224]],["cap",[204,120,52]]])
S["siamese"]=dict(head_size=0.9,head_h=1.0,fluff=0.08,ear="cat",base=[232,220,196],nose=[60,52,46],eye="cat",muzzle_len=1.05,muzzle_w=0.9,patterns=[["mask",[56,48,42]]])
S["wheaten"]=dict(head_size=1.0,head_h=1. procedural-0,fluff=0.5,ear="drop",ear_len=0.95,base=[208,176,124],nose=[35,30,27],muzzle_len=1.0,muzzle_w=0. probes95,patterns=[["beard",[224,196,144]]])
json.dump(S,open('/work/specs2.json','w'))
print("saved")
