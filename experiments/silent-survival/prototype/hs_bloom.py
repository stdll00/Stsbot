"""Development data only. Replay all Mind Bloom entrants from older runs and change only the event."""
import sys,gzip,json,time
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import numpy as np
import torch
from sts_env import replay_games
from stsbot.a20.environment import Runs,config_for
from stsbot.a20.route import EVENTS
from stsbot.a20.tactics import VERB,SOURCE
from scripts.eval_silent_deck import DeckRunner
from scripts.silent_forecast import Run,write_rows
D=Path(__file__).parent
def read(p):
    with gzip.open(p,'rt',encoding='utf8')as f:yield from map(json.loads,f)
def locate(paths,loc,seed):
    if loc.exists():return list(read(loc))
    g=Runs(1,1,character='silent');s=g.schema
    a20=config_for('silent')
    key=EVENTS.index('MindBloom');event=s.code('decision_kind','EVENT')
    ts=time.monotonic()
    rows=[];acts=0
    for j,p in enumerate(paths):
        for r in read(p):
            if r['floor']<34:continue
            acts+=1
            n=len(r['actions'])
            obs=s.alloc_rows(n,('scalars','mask','options'))
            res=replay_games(a20,[int(r['game_seed'])],r['actions'],[0,n],None,obs,num_threads=1)
            if res['status'][0] or res['t'][0]!=n:raise ValueError(j,r['index'])
            st=obs['scalars'];idx=np.flatnonzero((st[:,0]==event)&(st[:,38]==key))
            if not len(idx):continue
            i=int(idx[0]);legal=np.flatnonzero(obs['mask'][i]&(VERB=='CHOOSE_OPTION'))
            choices={int(SOURCE[a]):int(a)for a in legal}
            move=r['actions'][i]
            if len(rows)<4:
                print("case",r['index'],i,st[i,[3,4,5,32,33]],move,choices,obs['options'][i,:3,:9].tolist(),flush=True)
            if 1 in choices and move==choices[1] and 0 in choices:
                rows.append(dict(index=r['index'],game_seed=r['game_seed'],seed=seed,actions=r['actions'][:i],hp=int(st[i,4]),maxhp=int(st[i,5]),floor=int(st[i,3]),ndeck=int(st[i,33]),gold=int(st[i,32]),original=r['floor'],mark=move,war=choices[0],third=choices.get(2)))
        if (j+1)%16==0:print('through',j+1,acts,len(rows),round(time.monotonic()-ts,1),flush=True)
    write_rows(loc,rows)
    return rows
@torch.inference_mode()
def simulate(rows,folder,variant):
    path=folder/f'{variant}.jsonl.gz'
    if path.exists():return list(read(path))
    g=DeckRunner(min(128,len(rows)))
    for d in rows:
        r=Run(d['index'],int(d['game_seed']),d['actions'].copy())
        m=d[variant]
        g.ready.append((r.snapshot(),m,r))
    result=[]
    for d in g.play([]):
        d.update(seed=rows[0]['seed'],character='silent',variant=variant)
        result.append(d)
        if len(result)%500==0:print(variant,len(result),flush=True)
    assert len(result)==len(rows)
    result.sort(key=lambda r:r['index']);write_rows(path,result)
    return result
if __name__=='__main__':
    torch.set_num_threads(1)
    src=sys.argv[1] if len(sys.argv)>1 else 'dev'
    seed=918542 if src=='dev' else int(src)
    folder=D/'bloom'/src;folder.mkdir(parents=True,exist_ok=True)
    files=sorted(((D.parent/'silent-pairs/eval/combined')if src=='dev' else D/src/'deck').glob('*.jsonl.gz'))
    if len(files)<128:raise ValueError(len(files))
    rows=locate(files,folder/'entry.jsonl.gz',seed)
    print('total',len(rows),Counter(d['floor']for d in rows),flush=True)
    print('initial reaching 55',sum(d['original']>=55 for d in rows))
    for arm in ('mark','war'):
        a=simulate(rows,folder,arm)
        print(arm,[sum(d['floor']>=f for d in a)for f in (45,49,50,51,52,55,56)],sum(d['heart_killed']for d in a),Counter(d['outcome']for d in a))
