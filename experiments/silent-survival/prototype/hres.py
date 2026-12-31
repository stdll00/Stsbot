import json,gzip,sys
from pathlib import Path
from collections import Counter
D=Path(__file__).parent
def res(variant,src):
    data={}
    for p in sorted((D/'study'/variant/src).glob('*.jsonl.gz')):
        with gzip.open(p,'rt')as f:
            rows=[json.loads(l)for l in f]
            if rows:data[int(p.name.split('.')[0])]=rows[-1]
    return data
def show(src, variants,verbose=True):
    comp={}
    for v in variants or sorted(x.name for x in (D/'study').iterdir()):
        rows=res(v,src)
        if not rows:continue
        n=len(rows)
        b={j for j,d in rows.items()if d['base']}
        w={j for j,d in rows.items()if d['heart_killed']}
        mean=lambda k:round(sum(r[k]for r in rows.values())/n,2)
        c=Counter(min(4,(r['turns'][-1][0]-1)//3)for r in rows.values() if not r['heart_killed'])
        print(src,v,n,len(b),'->',len(w),'new',len(w-b),'lost',len(b-w),'death3/6/9/12/other',[c[i]for i in range(5)],'nodes',int(mean('nodes')),'sec',mean('seconds'))
        if verbose: print('  +',*sorted(w-b),'-',*sorted(b-w))
        comp.setdefault('base',set()).update(b);comp[v]=w
    if comp:print("possible",len(set().union(*comp.values())))
if __name__=='__main__':show(sys.argv[1],sys.argv[2:])
