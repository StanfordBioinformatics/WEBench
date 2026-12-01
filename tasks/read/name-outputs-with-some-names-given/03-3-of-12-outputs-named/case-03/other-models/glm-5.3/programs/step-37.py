# WHY: Update breed specs with breed-specific head cues (brindle APBT option, head sizes),
# save specs2.json compactly for the improved head renderer.
import json
S = json.load(open('/work/specs.json'))
# head-specific refinements from breed knowledge
S['am_bulldog'].update(head_size=1.15, head_h=1.02, jowls=1)
S['apbt'].update(head_size=1.05, head_h=1.0)
S['beagle'].update(head_size=0.92)
S['birman'].update(head_size=0.95, head_h=1.05)
S['eng_setter'].update(head_size=1.0)
S['havanese'].update(head_size=0.9)
S['pomeranian'].update(head_size=0.78)
S['ragdoll'].update(head_size=1.0, head_h=1.08)
S['saint'].update(head_size=1.22)
S['shiba'].update(head_size=0.9)
S['siamese'].update(head_size=0.92, head_h=1.12)
S['wheaten'].update(head_size=1.0)
# extra variants: APBT brindle and blue (common coat colors); beagle is fine
S['apbt_brindle'] = dict(S['apbt']); S['apbt_brindle']['patterns'] = [["brindle",[70,55,40]]]
S['apbt_blue'] = dict(S['apbt']); S['apbt_blue']['base'] = [128,132,140]
S['apbt_fawn'] = dict(S['apbt'])
# drop APBT's white_chest pattern for head shots (chest not visible)
S['apbt']['patterns'] = []
S['apbt_brindle']['patterns'] = [["brindle",[70,55,40]]]
S['apbt_blue']['patterns'] = []
json.dump(S, open('/work/specs2.json','w'))
print(list(S.keys()))
