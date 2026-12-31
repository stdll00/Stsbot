"""A compact critic. Fit matched worlds of a single entrance and turn, no game-specific ids."""
import numpy as np
from stsbot.a20.review import V
from pathlib import Path
import sys,time
D=Path(__file__).parent
C,P,Q=[V[k]for k in ('card','power','potion')]
SCALES={'Poison':16,'Vulnerable':3,'Weakened':2,'Shackled':5,'Noxious Fumes':3,'Strength':3,'Dexterity':3,'Frail':2,'Next Turn Block':7,'Thorns':3,'Plated Armor':5,'Accuracy':5,'Wraith Form v2':2,'IntangiblePlayer':1.6}
LIMITS={'Vulnerable':5,'Weakened':5,'Shackled':10,'Poison':60,'Strength':12,'Frail':4,'Dexterity':12,'IntangiblePlayer':3,'Thorns':12,'Noxious Fumes':12}
DEN=np.array([SCALES.get(p,1) for p in P])
CAP=np.array([LIMITS.get(p,10)for p in P])
HAND=['Heel Hook','Venomology','Burst','Malaise','PiercingWail','Footwork','Catalyst','Well Laid Plans','Adrenaline','Night Terror','Backflip','Wraith Form v2','After Image','Calculated Gamble','Bouncing Flask','Deflect','Noxious Fumes','Dodge and Roll','Backflip','Escape Plan','Leg Sweep','Cloak And Dagger','Acrobatics','Bullet Time','Apotheosis','Deadly Poison','Crippling Poison','Caltrops']
def parts(o):
    s=o['scalars'];hp=s[:,4];block=s[:,6];energy=np.minimum(8,s[:,7])
    foe=o['monsters'][:,0]
    boss=foe[:,3];need=np.maximum(0,s[:,67]-block)
    cards=o['cards'][:,:10]
    ids=np.where(cards[:,:,1]==1,cards[:,:,0],0)
    costs=cards[:,:,6]
    valid=(ids>0)&(costs>=-1)
    can=valid & (costs<=energy[:,None])
    ability=(.37*(ids>0)+.63*can)
    wall=(can&(cards[:,:,9]>0))*np.clip(cards[:,:,10],0,50)
    defense=wall.sum(1)
    wail=((ids==C.index('PiercingWail'))&can).any(1)
    ghost=((ids==C.index('Wraith Form v2'))&can).any(1)
    soak=defense+wail*np.maximum(0,np.minimum(6,foe[:,7]))*foe[:,8]+ghost*37
    gap=np.maximum(need-soak,0)
    powers=o['powers']
    pix=powers[:,:,1];owners=powers[:,:,0].clip(max=1)
    amt=powers[:,:,2].clip(-CAP[pix],CAP[pix])
    poison=(amt*(pix==P.index('Poison'))).sum(1)
    catalyst=((ids==C.index('Catalyst')) & can).any(1)
    hand_dmg=((cards[:,:,7]>0)*can*cards[:,:,8]).sum(1)
    scalars={
        'hp':hp/15,'last':hp.clip(max=15)/10,'enemy':boss/120,'lethal':boss.clip(max=120)/100,
        'energy':energy/2,'cards':s[:,12]/3,'block':block.clip(max=20)/10,
        'incoming':need/30,'gap':gap/25,'lethal_risk':(gap>=hp).astype(float),
        'threat':(need>=hp).astype(float),'shortfall':np.minimum(hp,gap)/16,
        'incoming_expected':np.maximum(0,s[:,66]-block)/30,'next':s[:,69]/36,
        'defense':defense.clip(max=65)/23,'effective_block':np.minimum(defense,need)/18,
        'damage':hand_dmg.clip(max=70)/30,'multi':(foe[:,8]>1).astype(float),
        'catalyst':catalyst*poison.clip(max=35)/17,'upgraded':((ids>0)*cards[:,:,4]).sum(1)/3,
    }
    return scalars,((ids,ability),(owners*len(P)+pix,amt/DEN[pix]),(o['potions'][:,:,1],1.))
GROUPS=(['card/'+c for c in C],['player/'+k for k in P]+['heart/'+k for k in P],['potion/'+k for k in Q])
def design(o):
    cols,tables=parts(o)
    x=[np.column_stack(list(cols.values()))];names=list(cols)
    for name,(ix,vals)in zip(GROUPS,tables):
        shape=(len(ix),len(name))
        arr=np.zeros(shape)
        np.add.at(arr,(np.arange(len(ix))[:,None],ix),vals)
        arr[:,0]=0
        x.append(arr);names.extend(name)
    return np.hstack(x),names
class Critic:
    def __init__(self,params):
        self.weights=params
        self.tables=[np.array([params.get(k,0.)for k in group])for group in GROUPS]
    def __call__(self,out):
        cols,tabs=parts(out)
        v=sum(self.weights.get(k,0.)*x for k,x in cols.items())
        for weights,(ids,vals)in zip(self.tables,tabs):v+=(weights[ids]*vals).sum(1)
        return v
def process(p):
    with np.load(p)as r:
        kills=r['kills'].sum();m=len(r['kills'])
        if 'sample' not in r:return m,kills,None
        x,names=design(r)
        ids=r['sample']
        turn=r['scalars'][:,9]
        won=r['kills'][ids];damage=r['damage'][ids];end=r['end'][ids]-turn
        end=np.where(won,8,end.clip(max=8))
        y=np.column_stack((2.5*damage+1350*won+118*end,3.0*damage+680*won+180*end+390*(end>=1)+300*(end>=2),2100*won+1.9*damage+180*(end>=2)+73*end))
        for t in np.unique(turn):
            b=turn==t
            x[b]-=x[b].mean(0)
            y[b]-=y[b].mean(0)
        return m,kills,(x,y,names)
def fit(folder):
    paths=sorted(folder.glob('*.npz'))
    data=[];ns=ks=0
    for path in paths:
        m,k,d=process(path)
        ns+=m;ks+=k
        if d:data.append(d)
    print('worlds',ns,'won',ks,'fights',len(paths),'entries',len(data))
    x=np.vstack([d[0]for d in data]);y=np.vstack([d[1]for d in data]);names=data[0][2]
    good=(np.abs(x).sum(0)>4)
    x=x[:,good];names=list(np.array(names)[good])
    print('design',x.shape)
    diag=np.ones(len(names))
    for i,k in enumerate(names):
        if k.startswith(('card/','potion/')):diag[i]=2.9
        elif k in ('enemy','hp'):diag[i]=.25
        elif k.startswith('heart/'):diag[i]=1.4
    for reg in (25,110,390):
        xtx=x.T@x;weights=np.linalg.solve(xtx+np.diag(reg*diag),x.T@y)
        print('regularization',reg,'fraction',np.round(1-((x@weights-y)**2).mean(0)/(y*y).mean(0),3))
        for i,w in enumerate(weights.T):
            pars={str(k):round(v,5)for k,v in zip(names,w)if abs(v)>=1.}
            if i==1 and reg==110:
                print('main',[(k,round(v,1))for k,v in pars.items() if '/' not in k])
                for grp in ('player','heart','card','potion'):
                    print(grp,sorted([(k.split('/')[1],round(v,1))for k,v in pars.items()if k.startswith(grp+'/')],key=lambda r:-abs(r[1]))[:16])
            tag=f'w{reg}t{i}'
            (D/'weights').mkdir(exist_ok=True)
            (D/'weights'/f'{tag}.json').write_text(json.dumps(pars,indent=1))
if __name__=='__main__':
    import json
    fit(D/'teaching'/sys.argv[1]/sys.argv[2])
