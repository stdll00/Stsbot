"""Local calibration on archived A20H runs, never fresh outcomes."""
from pathlib import Path
import time,json,gzip,sys
from collections import Counter
import torch,numpy as np
from scripts.silent_copilot_policy import Policy
from scripts.silent_heart_starts import heart_start
from scripts.silent_forecast import Run, write_rows
from scripts.ascension_replay import replay
from stsbot.a20.review import restore
from stsbot.a20.environment import Runs
from scout import examples,read
D=Path(__file__).parent
def sources(src):
    if src=='shield':yield from examples()
    elif src=='prior':yield from read('experiments/silent-heart/heart.jsonl.gz')
    elif src=='pairs':
        for p in sorted((D.parent/'silent-pairs/heart39/parts').glob('*.jsonl.gz')):
            yield list(read(p))[1]
    else:raise ValueError(src)

@torch.inference_mode()
def run(g,row,cls,variant,src,j):
    start=heart_start(row,'archive',src,schema=g.schema)
    t=start['start'];actions=row['actions'][:t]
    restore(g,Run(row['index'],int(row['game_seed']),actions.copy()).snapshot())
    policy=Policy(g,tactics=True,deck=True)
    policy.heart=obj=cls(g, policy._batch_follow, variant)
    turns=[];plans=[];s=g.schema
    before=time.monotonic()
    for i in range(600):
        obs=g.observe()
        state=obs['scalars'][0]
        turn=int(state[9])
        if not turns or turns[-1][0]!=turn:
            turns.append([turn,int(state[4]),int(obs['monsters'][0,0,3]),len(actions)])
        move,_=policy.suggest()
        if policy.last_heart_plan:
            plan=policy.last_heart_plan
            plans.append((len(actions),plan['prior'],plan['pick'],plan.get('reason','')))
        actions.append(move)
        if g.step([move])['terminated'][0]:
            break
    else:raise AssertionError("overrun")
    rec=dict(character='silent',seed=row['seed'],game_seed=row['game_seed'],index=row['index'],actions=actions,**g.result(0))
    assert replay(rec)['heart_reached']
    if getattr(obj,'hp_filter',None):
        obj.stats['pruned']=obj.hp_filter.pruned
    return dict(j=j,src=src,variant=variant,base=row['heart_killed'],basehp=row['hp'],basefloor=row['floor'], **rec,turns=turns,start=t,hp0=turns[0][1],seconds=round(time.monotonic()-before,2),plans=plans,nodes=obj.nodes,stats=dict(getattr(obj,'stats',{})),screen=getattr(obj,'screen',None))
def study(cls,variant,src,first=0,stride=1,until=999,subset=None):
    torch.set_num_threads(1)
    g=Runs(1,2026,character='silent')
    started=time.monotonic()
    for j,r in enumerate(sources(src)):
        if j>=until or j%stride!=first or (subset and j not in subset):continue
        dest=D/'study'/variant/src/f'{j:04d}.jsonl.gz'
        if dest.exists():continue
        result=run(g,r,cls,variant,src,j)
        write_rows(dest,[result])
        print(j,r['index'],r['heart_killed'],result['heart_killed'],result['turns'][-1][:3],result['hp'],result['nodes'],result['seconds'],round(time.monotonic()-started,1),flush=True)
if __name__=='__main__':
    from hpilot import Candidate
    args=sys.argv[1:]
    study(Candidate,*args[:2],*map(int,args[2:5]),subset=set(map(int,args[5:])))
