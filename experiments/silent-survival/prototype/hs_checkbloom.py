from hs_bloom import *
from scripts.silent_survival_panel import control
from scripts.silent_shield_starts import shield_start
if __name__=='__main__':
    torch.set_num_threads(1)
    folder=D/'bloom'/'dev'
    remaining=[]
    for name in ('mark','war'):
        rows=[r for r in read(folder/f'{name}.jsonl.gz')if r['act']==4]
        remaining.extend([(r['index'],name,r)for r in rows])
    g=Runs(1,1,character='silent')
    start=time.monotonic();stats=Counter()
    lane,stride=map(int,sys.argv[1:3])
    for i,(_,arm,row) in enumerate(sorted(remaining)):
        if i%stride!=lane:continue
        src=shield_start(row,arm,'mindbloom',schema=g.schema)
        result=control(src,folder/arm)
        stats[arm]+=1;stats[arm+'_heart']+=int(result['floor']>=56);stats[arm+'_kills']+=int(result['heart_killed'])
        if sum(stats[k]for k in ('mark','war'))%10==0:
            print(i,dict(stats),round(time.monotonic()-start,1),flush=True)
    print('done',dict(stats))
