import json,gzip,numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from stsbot.a20.environment import Runs,config_for
from stsbot.a20.review import V
from sts_env import replay_games
from scripts.silent_shield_starts import COHORTS
from stsbot.a20.silent_heart import HEART
from statistics import median
def read(p):
    with gzip.open(p,'rt')as f:yield from map(json.loads,f)
def examples():
    root=Path("experiments/silent-shield")
    for name in COHORTS:
        for r in read(root/f"{name}.jsonl.gz"):
            if r['floor']>=56: yield r
def run():
    g=Runs(1,1,character="silent")
    print("sigfields",g.env.world_sig_fields)
    print("powers",V["power"])
    a=[]
    pop=defaultdict(Counter)
    for j,r in enumerate(examples()):
        n=len(r['actions'])
        obs=g.schema.alloc_rows(n,('scalars','monsters','cards','potions','powers','relics','mask'))
        replay_games(config_for('silent'),[int(r['game_seed'])],r['actions'],[0,n],None,obs,num_threads=1)
        idx=np.flatnonzero(obs['scalars'][:,3]==56)
        t=idx[0];s=obs["scalars"][idx];k=obs["monsters"][idx,0,3]
        won=r["heart_killed"]
        relics=[V['relic'][x[0]] for x in obs["relics"][t] if x[0]]
        pots=[V["potion"][x[1]] for x in obs["potions"][t] if x[1]]
        row=dict(index=r['index'],seed=r['seed'],won=won,hp=int(s[0,4]),end=int(k[-1]),turns=int(s[-1,9]),relics=relics,pots=pots,decksize=int(s[0,33]),plans=len(r['heart_plans']),nodes=sum(q['nodes'] for q in r['heart_plans']),screen=(r['heart_plans'] or [{}])[0].get('actor_wins'))
        pop["survived_turns"][int(s[-1,9])]+=1
        pop['enemyhp'][int(k[-1]//100)]+=1
        pop['hp'][int(s[0,4]//10)]+=1
        if j in (0,2) or (won and j<35):
            print('case',j, row)
            for tt in dict.fromkeys(s[:,9]):
                t1=idx[np.argmax(s[:,9]==tt)]
                scal=obs['scalars'][t1]
                print('T',tt,scal[[4,6,7,12,13,14,15,66,67,68,69]],obs['monsters'][t1,0,:21], [(x[0].item(),V["power"][x[1]],x[2].item()) for x in obs["powers"][t1] if x[1]])
                if tt==1 and j==0: print('cards',obs['cards'][t1,:28,:7])
        a.append(row)
    print('summ',dict(pop))
    print('total',len(a),sum(r['won'] for r in a),int(np.mean([r['nodes'] for r in a])))
    print('wins',[(i,r['seed'],r['index'],r['hp'],r['turns'],r['screen']) for i,r in enumerate(a) if r['won']])
    print('potions',Counter((len(r['pots']),r['won'])for r in a))
    print('screen',Counter((r['screen'],r['won'])for r in a))
    print("decks",Counter(r['decksize']//5 for r in a))
    Path('../scout.json').write_text(json.dumps(a,indent=2))
if __name__=='__main__':run()
