# WHY: Write breed specs as a plain JSON file (no lambdas) in compact form.
import json
S = {}
S["am_bulldog"] = dict(size=0.85, fluff=0.12, ear="drop", ear_len=0.55, tail="drop",
  muzzle_len=0.85, muzzle_w=1.25, head_scale=1.15, base=[246,244,240], nose=[25,22,20],
  patterns=[["patch_eye",[155,100,58]]])
S["apbt"] = dict(size=0.80, fluff=0.08, ear="drop", ear_len=0.55, tail="drop",
  muzzle_len=1.0, muzzle_w=1.05, head_scale=1.1, base=[172,122,78], nose=[28,24,22],
  patterns=[["white_chest",[246,244,240]]])
S["beagle"] = dict(size=0.72, fluff=0.18, ear="drop", ear_len=1.25, tail="drop",
  muzzle_len=1.0, muzzle_w=0.9, base=[244,242,238], nose=[30,26,23],
  patterns=[["saddle",[48,45,44]],["cap",[48,45,44]],["tan_points",[168,112,58]],
    ["blaze",[248,246,242]],["white_chest",[248,246,242]],["white_paws",[248,246,242]]])
S["birman"] = dict(size=0.60, fluff=0.4, ear="cat", tail="drop", muzzle_len=0.95,
  muzzle_w=0.95, base=[238,228,208], nose=[150,120,110], eye="cat",
  patterns=[["mask",[88,72,58]],["gloves",[250,250,248]]])
S["eng_setter"] = dict(size=0.85, fluff=0.55, ear="drop", ear_len=1.3, tail="drop",
  muzzle_len=1.1, muzzle_w=0.85, base=[248,246,242], nose=[30,26,23],
  patterns=[["ticking",[205,122,60]],["ears",[212,138,72]]])
S["havanese"] = dict(size=0.55, fluff=0.75, ear="drop", ear_len=0.9, tail="drop",
  muzzle_len=0.9, muzzle_w=0.9, base=[240,232,214], nose=[35,30,28], patterns=[])
S["pomeranian"] = dict(size=0.40, fluff=0.85, ear="tri", tail="curl", muzzle_len=0.8,
  muzzle_w=0.75, head_scale=1.1, base=[230,158,86], nose=[28,24,22],
  patterns=[["cap",[222,148,74]]])
S["ragdoll"] = dict(size=0.65, fluff=0.55, ear="cat", tail="drop", muzzle_len=1.0,
  muzzle_w=1.0, base=[244,239,231], nose=[170,140,130], eye="cat",
  patterns=[["mask",[112,90,72]],["blaze",[250,250,248]]])
S["saint"] = dict(size=1.05, fluff=0.25, ear="drop", ear_len=0.85, tail="drop",
  muzzle_len=0.95, muzzle_w=1.3, head_scale=1.2, base=[251,250,247], nose=[30,26,24],
  patterns=[["patch_eye",[165,68,50]],["back_patch",[160,66,48]]])
S["shiba"] = dict(size=0.62, fluff=0.35, ear="tri", tail="curl", muzzle_len=0.95,
  muzzle_w=0.9, base=[212,130,60], nose=[30,26,23],
  patterns=[["urajiro",[247,240,224]],["cap",[204,120,52]]])
S["siamese"] = dict(size=0.60, fluff=0.08, ear="cat", tail="drop", muzzle_len=1.05,
  muzzle_w=0.9, base=[232,220,196], nose=[60,52,46], eye="cat",
  patterns=[["mask",[56,48,42]]])
S["wheaten"] = dict(size=0.75, fluff=0.5, ear="drop", ear_len=0.95, tail="drop",
  muzzle_len=1.0, muzzle_w=0.95, base=[208,176,124], nose=[35,30,27],
  patterns=[["beard",[224,196,144]]])
json.dump(S, open("/work/specs.json","w"))
print("saved", list(S.keys()))
