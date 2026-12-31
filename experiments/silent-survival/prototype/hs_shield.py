import time,sys,torch,numpy as np,json,gzip
from pathlib import Path
from scripts.silent_shield_starts import COHORTS,shield_start
from scripts.silent_forecast import Run,write_rows
from scripts.play_silent_heart import HeartRunner
from stsbot.a20.review import restore,V
from stsbot.a20.silent_shield import SilentShield
from stsbot.a20.heart_dominance import HeartDominance
from hstudy import D,read
from hpilot import bonus
def sources():
    for cohort in COHORTS:
        for r in read(Path('experiments/silent-shield')/f'{cohort}.jsonl.gz'):
            yield r
class Shield(SilentShield):
    def __init__(self,game,variant):
        super().__init__(game)
        self.variant=variant
        self.hp_filter=HeartDominance(game)
        self.width=15;self.depth=18;self.trials=4;self.carry_width=8
        if 'cheap' in variant:self.width=10;self.depth=16;self.trials=3;self.carry_width=6
        if 'six' in variant:self.trials=6
        self.cap=np.full(len(V['power']),300)
        for name,level in {'Vulnerable':3,'Weakened':4,'Poison':40,'Frail':3,'Strength':10,'IntangiblePlayer':3,'Thorns':10,'Noxious Fumes':9}.items():
            self.cap[V['power'].index(name)]=level
        self.power=V['power'].index('CorpseExplosionPower')
        if 'simple' in variant:return
        for name,score in {'Buffer':135,'Thorns':31,'Retain Cards':54,'Dexterity':45,'IntangiblePlayer':195,'Strength':27,'Envenom':36,'After Image':67,'Artifact':39,'Burst':31,'Draw':16,'Noxious Fumes':32,'Next Turn Block':12,'Wraith Form v2':18,'Energized':32,'Tools Of The Trade':44}.items():
            self.weights[0,V['power'].index(name)]=score
        for name,score in {'Poison':5,'Vulnerable':18,'Weakened':29,'Strength':-25,'Shackled':-17,'Artifact':-14}.items():
            self.weights[1,V['power'].index(name)]=score
        self.potions[1:]=70
        for name,score in {'GhostInAJar':310,'FairyPotion':370,'Weak Potion':132,'LiquidBronze':192,'Dexterity Potion':267,'DuplicationPotion':169,'PowerPotion':190,'SpeedPotion':123,'Block Potion':158,'Energy Potion':80,'GamblersBrew':125,'LiquidMemories':156,'Swift Potion':88,'EntropicBrew':219,'Poison Potion':54,'Fire Potion':33,'SteroidPotion':39,'EssenceOfSteel':211,'Regen Potion':215,'CultistPotion':215}.items():self.potions[V['potion'].index(name)]=score
        alt=dict(bonus)
        alt.update({'Corpse Explosion':114,'Catalyst':41,'Die Die Die':48,'Wraith Form v2':182,'Bouncing Flask':36,'PiercingWail':63,'Backflip':40,'Calculated Gamble':39,'Apotheosis':99,'After Image':46,'Venomology':64})
        self.bonuses=np.array([alt.get(c,0)for c in V['card']])
    def _values(self,out):
        if 'simple' in self.variant:return super()._values(out)
        s=out['scalars'];hp=s[:,4];block=s[:,6];energy=s[:,7];incoming=np.maximum(0,s[:,67]-block)
        alive_hp=out['monsters'][:,:,3].clip(min=0)
        n=(alive_hp>0).sum(1)
        powers=out['powers'];ids=powers[:,:,1]
        ws=self.weights[np.minimum(powers[:,:,0],1),ids]
        setup=(ws*powers[:,:,2].clip(-self.cap[ids],self.cap[ids])).sum(1)
        corpse=(ids==self.power).any(1)
        reserve=self.potions[out['potions'][:,:,1]].sum(1)
        resources=16.5*hp+reserve
        self._won=out['events'][:,self.clear]>0
        self._exit_value=255+resources
        cards=out['cards'][:,:10]
        hand=cards[:,:,1]==1
        afford=hand & (cards[:,:,6]>=-1) & (cards[:,:,6]<=energy[:,None])
        wall=afford&(cards[:,:,9]>0)
        defense=(wall*cards[:,:,10]).sum(1)
        best=(self.bonuses[cards[:,:,0]]+2.5*wall*cards[:,:,10]+1.35*(cards[:,:,7]>0)*cards[:,:,8])*hand*(.4+.6*afford)
        best.sort(axis=1);handval=best[:,-1]+.65*best[:,-2]+.3*best[:,-3]
        tempo=2.3*alive_hp.sum(1) + 165*n - 192*(corpse&(n>1))
        base=resources + setup - tempo
        if 'speed' in self.variant:
            base-=1.3*alive_hp.sum(1);base+=50*(n==1)
        partial=base-10*incoming+29*energy+7*s[:,12]+.44*handval+1.5*np.minimum(block,s[:,67])
        future=(incoming-defense).clip(min=0)
        final=base+.81*handval-2.3*incoming-8.5*np.minimum(future,hp+10)+.9*np.minimum(block,s[:,67])
        return final,partial,incoming
    def _select(self,best,legal):
        prior=super()._select(best,legal)
        if prior is None or 'simple' in self.variant:return prior
        val=best[:,legal];valid=np.isfinite(val);survive=self.alive[:,legal]
        gap=np.where(valid,(val.max(1,keepdims=True)-val).clip(0,390),260)
        gap+=115*(survive.any(1,keepdims=True)&~survive)
        return int(legal[np.argmin(np.where(valid.any(0),gap.mean(0),np.inf))])
@torch.inference_mode()
def main(variant,lane,stride,limit=999):
    torch.set_num_threads(1)
    start=time.monotonic()
    runner=HeartRunner(shield=True);g=runner.game;runner.policy.heart=None
    for j,r in enumerate(sources()):
        if j%stride!=lane or j>=limit:continue
        path=D/'shield'/variant/f'{j:04d}.jsonl.gz'
        if path.exists():continue
        src=shield_start(r,'archive',r['cohort'],schema=g.schema)
        runner.shield=Shield(g,variant)
        runner.shield_plans=[];runner.plans=[]
        p=Run(r['index'],int(r['game_seed']),r['actions'][:src['start']])
        restore(g,p.snapshot());runner.slots[0]=p;runner.active[0]=runner.real[0]=True
        row,=runner.play([])
        row.update(seed=r['seed'],variant=variant,character='silent',cohort=r['cohort'],nodes=runner.shield.nodes,pruned=runner.shield.hp_filter.pruned,j=j)
        check=shield_start(row,'archive',r['cohort'],schema=g.schema)
        row.update(hp0=src['shield_hp'],basehp=src['heart_start_hp']or 0,basepots=src['heart_start_potions']or 0,newhp=check['heart_start_hp']or 0,newpots=check['heart_start_potions']or 0,oldwin=r['heart_killed'])
        write_rows(path,[row])
        print(j,r['index'],row['hp0'],row['basehp'],row['newhp'],row['basepots'],row['newpots'],row['nodes'],row['pruned'],round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main(sys.argv[1],*map(int,sys.argv[2:]))
