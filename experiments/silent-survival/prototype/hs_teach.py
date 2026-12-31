"""Offline teacher. All continuations start from synthetic draws after the public Heart entrance."""
from pathlib import Path
import sys,time
import torch,numpy as np
from hstudy import sources,D,heart_start,Run,Runs,restore
from hpilot import Candidate
KEEP=['scalars','cards','cards_b','powers','relics','potions','monsters']
class Teacher(Candidate):
    def __init__(self,g,trials,width,mode):
        super().__init__(g,None,mode)
        self.trials=trials;self.turns=22;self.width=width;self.depth=19;self.carry_width=1
    def _values(self,out):
        u,v,w=super()._values(out)
        self.obs=out; self.inc=w
        return u,v,w
    def _record(self,best,samples,first,scores,finished,dead):
        out=self.obs;s=out['scalars']
        alive=~(out['terminated'].astype(bool)|self._won|out['truncated'].astype(bool)|(out['error_code']!=0))
        crossing=alive & (s[:,9]>self.actual_turn)
        self.wins[samples[finished & self._won]]=True
        ended=finished&dead
        np.minimum.at(self.loss_boss,samples[ended],out['monsters'][ended,0,3])
        if crossing.any():
            points=scores-.62*self.inc+9*s[:,7]+2*s[:,12]
            self.branches.append(dict(sample=samples[crossing],points=points[crossing],**{k:out[k][crossing]for k in KEEP}))
    def collect(self,seeds):
        env=self.game.env
        turn=1; trials=len(seeds)
        roots,failed=env.pool_roots(np.zeros(trials,dtype=np.int32),seeds,strict=False)
        if len(failed):raise RuntimeError('failed world')
        sample=np.arange(trials)
        mask=self.game.observe()['mask'][0]
        wave=roots,sample,None,np.broadcast_to(mask,(trials,len(mask)))
        trace=[];self.nodes=0
        won=np.zeros(trials,dtype=np.int16); stopped=np.zeros_like(won); damage=np.zeros_like(won)
        # One fixed sample per game. Only use its next-turn state after the engine plays the enemy phase.
        try:
            for i in range(self.turns-1):
                if wave is None:break
                self.wins=np.zeros(trials,dtype=bool);self.actual_turn=turn+i;self.branches=[];self.loss_boss=np.full(trials,800,dtype=np.int16)
                active=wave[1];wave=self._turn(wave,turn,i,None)
                stopped[active]=turn+i;damage[active]=800-self.loss_boss[active]
                won[self.wins]=1;damage[self.wins]=800
                if wave is None:break
                ids,worlds,first,masks=wave
                keep=~self.wins[worlds]
                env.pool_release(ids[~keep])
                if not keep.any():break
                wave=ids[keep],worlds[keep],first[keep],masks[keep]
                data={k:np.concatenate([b[k]for b in self.branches])for k in self.branches[0]}
                best=[np.argmax(np.where(data['sample']==w,data['points'],-np.inf))for w in worlds[keep]]
                obs={k:x[best]for k,x in data.items()}
                assert np.array_equal(obs['sample'],wave[1]) and np.all(obs['scalars'][:,9]==turn+i+1)
                trace.append(obs)
            stats=dict(kills=won,end=stopped,damage=damage)
            if trace:
                stats.update({k:np.concatenate([x[k] for x in trace]) for k in trace[0]})
            return stats
        finally:
            env.pool_clear()
def generate(src,first,stride,mode,worlds=48,width=9,limit=999):
    torch.set_num_threads(1)
    root=D/'teaching'/f'{mode}-{worlds}-{width}'/src
    root.mkdir(parents=True,exist_ok=True)
    g=Runs(1,1,character='silent')
    tut=Teacher(g,worlds,width,mode)
    stamp=time.monotonic()
    for j,r in enumerate(sources(src)):
        if j%stride!=first or j>=limit:continue
        dst=root/f'{j:04d}.npz'
        if dst.exists():continue
        t=heart_start(r,'train',src,schema=g.schema)['start']
        restore(g,Run(r['index'],int(r['game_seed']),r['actions'][:t]).snapshot())
        seeds=113771 + 49177*j + 997873*np.arange(worlds)
        results=tut.collect(seeds)
        with (dst.with_suffix('.tmp')).open('wb')as f:np.savez_compressed(f,**results)
        dst.with_suffix('.tmp').replace(dst)
        print(j,len(results.get('sample',[])),results['kills'].sum(),round(results['end'].mean(),2),tut.nodes,round(time.monotonic()-stamp,1),flush=True)
if __name__=='__main__':
    args=sys.argv[1:]
    generate(args[0],int(args[1]),int(args[2]),args[3],*map(int,args[4:]))
