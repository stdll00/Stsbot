import numpy as np
from stsbot.a20.silent_heart import SilentHeart,V
from stsbot.a20.heart_beam import HeartBeam
from stsbot.a20.tactics import CARDS,VERB,SOURCE
from collections import Counter
bonus={'PiercingWail':45,'Catalyst':55,'Bouncing Flask':35,'After Image':140,'Deflect':14,'Noxious Fumes':67,'Malaise':95,'Wraith Form v2':157,'Cloak And Dagger':4,'Dodge and Roll':18,'Adrenaline':90,'Backflip':25,'Acrobatics':42,'Footwork':115,'Leg Sweep':47,'Well Laid Plans':50,'Blade Dance':15,'Burst':38,'Burst+':38,'Prepared':8,'Escape Plan':20,'Calculated Gamble':27,'Nightmare':22,'Crippling Poison':30,'Blur':20,'Dash':8,'Apotheosis':130}
class Candidate(SilentHeart):
    def __init__(self,game,follow,variant):
        super().__init__(game,follow)
        self.variant=variant
        self.stats=Counter()
        self.bonus=np.array([bonus.get(c,0) for c in V['card']])
        self.wail=V['card'].index('PiercingWail')
        self.wraith=V['card'].index('Wraith Form v2')
        if variant=='old':return
        self.depth=20
        self.width=15
        self.carry_width=9
        self.trials=4
        self.turns=3
        self.aggr=variant.startswith('fast')
        player={"After Image":165,"Noxious Fumes":66,"Thorns":48,"Strength":21,"Dexterity":62,"IntangiblePlayer":250,"Accuracy":14,"Envenom":62,"Infinite Blades":22,"Next Turn Block":12,"Retain Cards":52,"Draw Card":25,"Energized":30,"Wraith Form v2":95,"Blur":24,"Tools Of The Trade":44,"Thousand Cuts":35,"DexLoss":-50}
        enemy={"Poison":11,"Strength":-50,"Weakened":44,"Artifact":-14,"Vulnerable":22,"Shackled":-28}
        for o,t in enumerate((player,enemy)):
            for key,val in t.items():
                if key in V['power']:self.weights[o,V['power'].index(key)]=val
        if 'wide' in variant:self.width=24;self.carry_width=12
        if 'deep' in variant:self.turns=4
        if 'cheap' in variant:self.trials=3;self.width=10;self.carry_width=5
        if 'trim' in variant:
            from stsbot.a20.heart_dominance import HeartDominance
            self.hp_filter=HeartDominance(game)
        self.cap=np.full(len(V['power']),99999)
        for name,n in {'Vulnerable':4,'Weakened':4,'Poison':70,'Frail':4,'Strength':13,'IntangiblePlayer':3,'Thorns':10,'Noxious Fumes':12}.items():
            self.cap[V['power'].index(name)]=n
        if variant.startswith('guard'):
            for name,score in {'Buffer':195,'Wraith Form v2':53,'Thorns':70,'Retain Cards':110,'Dexterity':75,'IntangiblePlayer':238,'Strength':19,'Envenom':118,'After Image':188,'Artifact':115,'Burst':58,'Draw':27,'Noxious Fumes':58,'Next Turn Block':11}.items():
                self.weights[0,V['power'].index(name)]=score
            self.weights[1,V['power'].index('Vulnerable')]=19
            self.weights[1,V['power'].index('Strength')]=-71
            self.weights[1,V['power'].index('Shackled')]=-75
            self.weights[1,V['power'].index('Poison')]=10
            self.weights[1,V['power'].index('Artifact')]=-23
            for name,score in {'Heel Hook':18,'Venomology':135,'Burst':50,'Malaise':146,'PiercingWail':82,'Footwork':131,'Catalyst':80,'Well Laid Plans':110,'Adrenaline':125,'Night Terror':50,'Backflip':40,'Wraith Form v2':165,'After Image':145,'Calculated Gamble':44,'Bouncing Flask':60,'Deflect':17}.items():
                self.bonus[V['card'].index(name)]=score
            for name,score in {'GhostInAJar':255,'FairyPotion':260,'Weak Potion':83,'LiquidBronze':55,'Dexterity Potion':59,'DuplicationPotion':75,'PowerPotion':88,'SpeedPotion':60,'Block Potion':115,'Energy Potion':53,'GamblersBrew':77,'LiquidMemories':103,'Swift Potion':72,'EntropicBrew':135}.items():
                self.potions[V['potion'].index(name)]=score
        if 'more' in variant:
            self.trials=7
        if 'auto' in variant:
            self.trials=6
        self.critic=None
        if 'learn' in variant:
            from hs_linear import Critic,D
            import json,re
            tag=re.search(r'w[0-9]+t[012]',variant)[0]
            self.critic=Critic(json.loads((D/'weights'/f'{tag}.json').read_text()))
            self.mix=.87 if 'pure' in variant else (.28 if 'lite' in variant else .61)
        if 'six' in variant:self.trials=6
        if 'tiny' in variant:self.width=10;self.carry_width=6
    def _turn(self,wave,turn,ahead,best):
        self.present=turn+ahead
        return super()._turn(wave,turn,ahead,best)
    def _search(self,turn,mask,legal):
        if 'auto' in self.variant:
            self.turns=(4,3,2)[turn%3]
        return super()._search(turn,mask,legal)
    def _values(self,out):
        if self.variant=='old':return super()._values(out)
        value,_,incoming=HeartBeam._values(self,out)
        self._won=out['events'][:,self.clear]>0
        s=out['scalars']
        hp=s[:,4];block=s[:,6];energy=s[:,7]
        enemy=out['monsters'][:,0]
        boss=enemy[:,3]
        cards=out['cards'][:,:10]
        hand=(cards[:,:,1]==1)
        ids=cards[:,:,0]
        costs=cards[:,:,6]
        afford=hand & (costs<=energy[:,None]) & (costs>=-1)
        planned=afford & (cards[:,:,9]>0)
        defense=(planned*cards[:,:,10]).sum(1)
        beats=(ids==self.wail)&afford
        defense+=np.minimum(6,enemy[:,7])*enemy[:,8]*beats.any(1)
        defense+=32*((ids==self.wraith)&afford).any(1)
        future=np.maximum(0,incoming-defense)
        tactical=self.bonus[ids]+0.5*(cards[:,:,7]>0)*cards[:,:,8]+3*planned*cards[:,:,10]
        sorted_best=np.sort(tactical*hand*(.3+.7*afford),axis=1)
        hand_value=sorted_best[:,-1]+.65*sorted_best[:,-2]+.36*sorted_best[:,-3]+.17*sorted_best[:,-4]
        if self.aggr:
            value+=5.5*hp-1.8*boss
        else:
            value+=9*hp-.6*boss
        value+=3*np.minimum(hp,15)
        partial=value-8*incoming+25*energy+7*s[:,12]+4*np.minimum(6,block)+.37*hand_value-2*future
        final=value+.94*hand_value-9*np.minimum(future,hp+12)-3*incoming+4*np.minimum(8,block)
        if self.variant.startswith(('guard','bound')):
            powers=out['powers'];levels=powers[:,:,2]
            over=levels-np.clip(levels,-self.cap[powers[:,:,1]],self.cap[powers[:,:,1]])
            adjust=-(over*self.weights[np.minimum(powers[:,:,0],1),powers[:,:,1]]).sum(1)
            if self.variant.startswith('guard'):
                adjust+=2.9*hp+.23*boss+4*np.minimum(hp,18)
                partial+=10*np.minimum(block,3)+5*energy
            final=np.clip(final+adjust,-1290,3900)
            partial+=adjust
        if self.critic is not None:
            target=(s[:,9]>self.present)&(out['terminated']==0)&(out['error_code']==0)&(out['truncated']==0)
            if target.any():
                model=self.critic({k:out[k][target]for k in ('scalars','powers','cards','monsters','potions')})
                adjusted=.55*(model+1100)
                final[target]=np.clip(self.mix*adjusted+(1-self.mix)*final[target],-1700,3900)
        return final,partial,incoming
    def _select(self,best,legal):
        selected=super()._select(best,legal)
        if selected is None or self.variant=='old' or 'plain' in self.variant:return selected
        val=best[:,legal]
        finite=np.isfinite(val)
        winners=self.victories[:,legal]
        survival=self.alive[:,legal]
        top=val.max(1,keepdims=True)
        gap=np.where(finite,(top-val).clip(0,420),260)
        gap+=90*(np.any(survival,axis=1,keepdims=True)&~survival)
        gap-=60*winners
        return int(legal[np.argmin(np.where(finite.any(0),gap.mean(0),np.inf))])
