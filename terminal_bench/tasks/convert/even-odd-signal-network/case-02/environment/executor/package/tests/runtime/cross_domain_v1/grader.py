"""Separate post-submission Harbor verifier; no calls to Astra."""
import argparse
import json
from pathlib import Path
from . import core


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--task',required=True)
    ap.add_argument('--recipe',default='/app/submission/recipe.json')
    ap.add_argument('--out',default='/logs/verifier');a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    t=json.loads(Path(a.task).read_text())
    result={'case_id':t['id'],'operation':t['operation'],'domain':t['domain'],
            'variant':t['variant'],'counts':t['counts'],'reward':0}
    path=Path(a.recipe)
    if not path.is_file():result['outcome']='no_submission'
    else:
        try:recipe=json.loads(path.read_text())
        except Exception as e:result.update(outcome='invalid_json',error=str(e));recipe=None
        if recipe is not None:
            primary=core.grade(t,recipe);result['primary']=primary
            if not primary.get('valid'):result['outcome']='invalid_recipe'
            else:
                fresh=[];literal=core.construct(t,recipe)
                wrong=None
                seeds=[] if t['domain']=='vision' else t['private']['fresh_instance_seeds']
                eval_seeds=t['private']['evaluation_seed_book']
                if t['domain']!='vision' and len(eval_seeds)!=len(seeds)+1:
                    raise ValueError('private evaluation seed book length mismatch')
                for i,seed in enumerate(seeds):
                    ft=core.generate(t['block'],t['variant'],seed,t['level'],eval_seeds[i+1])
                    ref=core.grade(ft,ft['reference'])
                    ans=core.grade(ft,recipe)
                    fresh.append({'seed':ft['seed'],'reference':ref,'candidate':ans,
                                  'literal':core.grade(ft,{},literal=literal)})
                    if i==0 and t['source'] and set(t['source'])==set(ft['source']):
                        wrong=core.grade(t,recipe,source_override=core.sources(ft))
                qualified=all(x['reference'].get('success') for x in fresh)
                passed=bool(primary.get('success')) and qualified and all(x['candidate'].get('success') for x in fresh)
                # Wrong-source controls are reported separately: applicability depends
                # on whether the public specification selects a new function.
                result.update(fresh=fresh,fresh_passed=sum(x['candidate'].get('success',False) for x in fresh),
                              fresh_n=len(fresh),reference_qualified=qualified,wrong_source=wrong,
                              outcome='success' if passed else ('feasibility_unknown' if not qualified else 'valid_wrong'),
                              reward=int(passed),
                              scope_note=('Primary-only historical visual anchor, no fresh-donor or fresh-image evidence.' if t['domain']=='vision' else
                                          'Fresh applications reuse one sealed program; they are not independent Astra trials.'))
    core.write(out/'metrics.json',result)
    (out/'reward.txt').write_text(str(result['reward'])+'\n')
    print(json.dumps({'case_id':result['case_id'],'outcome':result['outcome'],'reward':result['reward']}))


if __name__=='__main__':main()
