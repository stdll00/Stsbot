import {readFileSync} from "node:fs";
import {createHash} from "node:crypto";
import assert from "node:assert/strict";
import * as ort from "../runs/advisor-site/ort.wasm.min.mjs";
import {evaluate} from "../runs/advisor-site/inference.mjs";
import {decide,recommendation} from "../runs/advisor-site/combat.mjs";
import {parseSeed,formatSeed,finalFloor} from "../runs/advisor-site/seed.mjs";
import {recovery} from "../runs/advisor-site/route.mjs";
import {buildJournal,outcome} from "../runs/advisor-site/journal.mjs";
import {eventName,eventChoice} from "../runs/advisor-site/events.mjs";
import {bankFor} from "../runs/advisor-site/fork.mjs";
import {firstDifference,sharedDecisions,unpackExample} from "../runs/advisor-site/compare.mjs";
import {bestCycle,deckStatus} from "../runs/advisor-site/power.mjs";
const powerCases=JSON.parse(readFileSync("runs/advisor-site/power-cases.json"));
const [safe,unsafe,two,three]=powerCases;
assert.deepEqual([safe.previous.hp,safe.hp],[49,68]);
assert.deepEqual([safe.previous.turns,safe.frames.at(-1).turn],[10,9]);
for(const [example,laps,damage,keptHp] of [[safe,17,152,true],[unsafe,4,88,false]]){
  const loop=bestCycle(example.frames);
  assert.equal(loop.laps,laps);
  assert.equal(loop.damage,damage);
  assert.equal(loop.safe,keptHp);
  assert.equal(loop.balanced,true);
  const pass=example.frames.slice(loop.i,loop.i+2*loop.width+1);
  assert.equal(bestCycle(pass.slice(0,-1)),undefined);
  for(const change of [{turn:42},{position:null},{boss:pass[0].boss}]){
    assert.equal(bestCycle([...pass.slice(0,-1),{...pass.at(-1),...change}]),undefined);
  }
}
assert.match(deckStatus("silent",two).facts[0],/残像 2枚/);
assert.match(deckStatus("silent",three).facts[0],/残像 3枚/);
assert.equal(two.win,true);
assert.equal(three.win,false);
assert.match(deckStatus("watcher",unsafe).title,/攻撃時/);
assert.match(deckStatus("watcher",{...safe,relics:["Snecko Eye"]}).title,/変動/);
const versions=JSON.parse(readFileSync("runs/advisor-site/versions.json"));
assert.equal(parseSeed(versions.models.silent.example),"14844251423900290996");
assert.deepEqual(versions.models.silent.examples.map(e=>parseSeed(e.seed)),
  ["14844251423900290996","9225106750088465577","17581108320874744813","9976855668059727242","14503501355134772913"]);
for(const hero of Object.keys(versions.previous)){
  const model=versions.models[hero];
  assert.notEqual(model.version,versions.previous[hero].version);
  assert.equal(formatSeed(parseSeed(model.example)),model.example);
}
const a=[{chosen:9},{chosen:3}];
assert.equal(firstDifference(a,[...a]),-1);
assert.equal(firstDifference(a,[{chosen:9},{chosen:8}]),1);
assert.equal(firstDifference(a,[{chosen:0}]),0);
const guarded={moves:[{id:42},{id:17}],scores:[8,2],keyGuard:{action:17,reason:"route"}};
assert.deepEqual(await decide(null,null,null,guarded),{values:[8,2],best:1});
await assert.rejects(decide(null,null,null,{...guarded,keyGuard:{action:88}}),/Unavailable key/);
const guided={kind:"MAP",moves:[{id:99},{id:0}],scores:[2,-3],guide:0};
assert.equal((await decide(null,null,null,guided)).best,1);
assert.match(recommendation(guided),/経路/);
assert.equal((await decide(null,null,null,{...guided,keyGuard:{action:99}})).best,0);
await assert.rejects(decide(null,null,null,{...guided,guide:8}),/Unavailable guide/);
const searched={moves:guided.moves,scores:guided.scores,search:{action:0,turns:1,trials:2,changed:true}};
assert.deepEqual(await decide(null,null,null,searched),{values:guided.scores,best:1});
assert.match(recommendation(searched),/先読み.*変更/);
const elite={...searched,search:{...searched.search,turns:2,encounter:{floor:40,active:true}}};
assert.match(recommendation(elite),/エリート戦.*2ターン先読み/);
assert.match(recommendation({...elite,city:true}),/第2幕ボス戦.*2ターン先読み/);
const protectedRun={...elite,keyGuard:{action:99,reason:"smoke"}};
assert.equal((await decide(null,null,null,protectedRun)).best,0);
assert.match(recommendation(protectedRun),/緑の鍵/);
assert.match(recommendation({kind:"CAMPFIRE",deckGuide:true}),/回復/);
await assert.rejects(decide(null,null,null,{...searched,search:{action:9}}),/Unavailable search/);
ort.env.wasm.numThreads=1;
const read=path=>readFileSync("runs/advisor-site/"+path);
const bank=new Float32Array(Uint8Array.from(read("vectors.bin")).buffer);
const v=JSON.parse(read("vocab.json"));
const session=await ort.InferenceSession.create(Uint8Array.from(read("ironclad-v2.onnx")),{executionProviders:["wasm"]});
const fixtures=JSON.parse(readFileSync("runs/expected.json"));
let good=0;
for(const test of fixtures){
  const {values,best}=await evaluate(ort,session,v,bank,test.state);
  const err=Math.max(...values.map((x,i)=>Math.abs(test.values[i]-x)));
  console.log(test.key,err,best,test.best);
  if(best===test.best && err<0.001) good++;
}
assert.equal(fixtures.length,14);
assert.equal(good,fixtures.length);

const run = JSON.parse(read("run.json"));
const id=x=>x;
const journal=buildJournal(run,{jp:id,potions:{},title:f=>f.kind,name:m=>m.name||m.verb,where:m=>m.name,rooms:{},changes:()=>""});
assert.equal(journal.length,57);
assert.deepEqual(journal.flatMap(s=>s.steps.map(x=>x.i)),run.frames.map((_,i)=>i));
assert.equal(journal.flatMap(s=>s.rows.filter(r=>r.topic==="カード報酬")).length,29);
assert.equal(journal[6].start,61);
assert.equal(journal[6].arrival,62);
assert.match(journal[6].rows[0].detail,/ELITE/);
assert.match(journal[27].heading,/中毒者/);
assert.match(outcome(run,418,id,{}),/-85 G.*Torii/);
assert.match(outcome(run,42,id,{}),/削除 Strike_R.*追加 Evolve/);
assert.match(outcome(run,121,id,{}),/強化 Dark Embrace\+/);
assert.match(outcome(run,839,id,{}),/青い鍵/);
assert.match(outcome(run,1194,id,{}),/GamblersBrew/);
assert.match(outcome(run,780,id,{}),/最大HP -7/);
assert.match(eventChoice(run.frames[499].moves[1],run.frames[499],id,{}),/Ice Cream/);
assert.match(eventChoice(run.frames[418].moves[0],run.frames[418],id,{}),/85 G/);
for(const key of JSON.parse(read("encoder.json")).v.event.slice(1))assert.notEqual(eventName(key),key);
function checkPiles(f) {
  for(const key of ["draw","discard","exhaust"]){
    const counts=Object.values(f.piles[key]);
    assert(counts.every(n=>Number.isInteger(n)&&n>0));
    const total=counts.reduce((a,b)=>a+b,0);
    // Very large exhaust piles can exceed the simulator's observation limit.
    if(f.overflow)assert(total<=f[key]);
    else assert.equal(total,f[key],key);
  }
}
assert.equal(finalFloor(run),57);
assert.equal(finalFloor({win:false,frames:[{floor:56}]}),56);
assert.equal(finalFloor({win:false,endFloor:52,frames:[{floor:51}]}),52);
assert.equal(run.frames[4].piles.draw.Strike_R,4);
assert.equal(run.frames[6].piles.discard.Bash,1);
assert.equal(run.frames[4].hand[2].attack,8);
assert.equal(run.frames[4].hand[0].guard,5);
assert.equal(formatSeed(run.seed),"45GQMYXH920N6");
assert.equal(parseSeed("45gqmyxh92on6"),run.seed);
assert.throws(()=>parseSeed("???"));
assert.equal(run.frames[72].enemies[1].special,"CHARGE");
assert.equal(run.frames[240].enemies[0].special,"SPLIT");
assert.match(recovery(run.frames,1188,run),/回復 0/);
assert.match(recovery(run.frames,14,run),/48 → 54/);
assert.match(recovery(run.frames,585,run),/107 → 112/);
const {instance:{exports:engine}}=await WebAssembly.instantiate(read("engine.wasm"));
{
  // Replay both sides of every quick comparison. No recorded action may override
  // the recommendation or diverge from a legal A20H engine transition.
  const {columns}=JSON.parse(read("encoder.json"));
  const expected={
    silent:[[506,33,0],[491,33,25],[534,40,0],[1352,55,17]],
    ironclad:[[770,40,104]],
    defect:[[429,33,0]],
    watcher:[[322,33,0]]
  };
  let count=0;
  const extra={silent:[[848,56,7]],defect:[[809,55,33]],watcher:[[629,55,17],[654,55,0],[681,55,13]]};
  const double={defect:[[689,50,0]],watcher:[[519,50,0],[598,50,0]]};
  const combined={defect:[[740,55,0]],watcher:[[670,55,20],[640,55,0]]};
  const recordings={"v1.17":{silent:[[24,3,0],...expected.silent]},"v1.7":expected,"v1.8":extra,"v1.9":double,"v1.9.1":combined};
  for(const [hero,{examples,version}] of [versions.models,versions.trial,versions.doubleBoss,versions.combinedTrial,versions.searchTrial,versions.supplyTrial,versions.deckTrial,versions.bossTrial,versions.powerTrial,versions.stanceTrial].flatMap(Object.entries)){
    const trial=version!=="v1.7"&&version!=="v1.17";
    const horizon=version==="v1.10";
    const supplies=version==="v1.11"||version==="v1.12";
    const trained=version==="v1.13";
    const stance=version==="v1.15";
    const power=version==="v1.14"||stance;
    const cases=power||horizon||supplies||trained?examples.map(e=>e.fork):recordings[version][hero];
    const index=["ironclad","silent","defect","watcher"].indexOf(hero);
    assert.equal(examples.length,cases.length);
    for(const [n,example] of examples.entries()){
      const bytes=read("match-"+(example.id??example.seed)+".json.gz");
      const [[old],[current]]=await unpackExample(bytes,example,hero,version);
      await assert.rejects(unpackExample(bytes,{...example,to:"v0.0"},hero,version),/version mismatch/);
      assert.equal(current.previous,example.to??false);
      const at=firstDifference(old.frames,current.frames);
      const target=version==="v1.17"&&n>0?"v1.7":version;
      const shared=sharedDecisions(old,target,true);
      if(hero==="ironclad"){
        assert.equal(shared,0);
        assert.equal(current.frames[at].keyGuard.reason,"smoke");
        assert.deepEqual([old.endFloor,current.endFloor],[52,57]);
      }else if(target==="v1.17"){
        assert.equal(shared,0);
        assert.equal(current.frames[at].silentAssist,"shop/Pain");
        assert.match(recommendation(current.frames[at]),/呪い/);
        const remove=current.frames[at+1];
        assert.equal(remove.moves.find(m=>m.id===remove.chosen).name,"Pain");
      }else if(power){
        assert.equal(shared,0);
        const result=current.frames[at].search;
        if(stance){
          assert(result.stancePlan);
          assert.equal(result.prior,old.frames[at].chosen);
          assert.match(recommendation(current.frames[at]),/^循環の準備・/);
        }else assert(result.deckPower);
        assert.equal(old.version,(stance?versions.stanceTrial:versions.powerTrial)[hero].from);
      }else{
        assert(shared>0&&shared<=at);
        const first=trained?50:supplies?(old.version==="v1.11"?55:53):horizon?(hero==="watcher"?56:33):version==="v1.9"?50:trial?versions.trial[hero].final.first:33;
        assert.equal(current.frames[shared].floor,first);
        if(supplies){
          const frame=current.frames[at];
          assert.equal(hero,"watcher");
          assert(frame.floor>=53&&frame.floor<=55);
          if(frame.floor===55){
            assert.equal(!!frame.search.reserve,version==="v1.11");
          }else assert(frame.search.supplies);
          assert.equal(sharedDecisions({...old,version:"v1.9.1"},version,true),0);
          if(frame.floor!==55){
            const {trials,turns}=versions.supplyTrial[hero].settings.supplies;
            assert.deepEqual([frame.search.trials,frame.search.turns],[trials,turns]);
          }
        }
        if(trained){
          assert.equal(old.version,"v1.12");
          assert([50,51].includes(current.frames[at].floor));
          assert.equal(sharedDecisions({...old,version:"v1.11"},version,true),0);
        }
        if(horizon){
          assert.equal(current.frames[at].floor,first);
          const {trials,turns}=versions.searchTrial[hero].budget;
          const search=current.frames[at].search;
          assert.deepEqual([search.trials,search.turns],[trials,turns]);
          assert.equal(sharedDecisions({...old,version:"v1.6"},version,true),0);
        }
        assert.deepEqual(old.frames.slice(0,shared),current.frames.slice(0,shared));
        assert.equal(sharedDecisions({...old,frames:old.frames.slice(0,shared-1)},target,true),shared-1);
      }
      assert.equal(sharedDecisions(old,version,false),0);
      if(!trial&&target!=="v1.17")assert.equal(sharedDecisions(old,"v1.8",true),0);
      assert.deepEqual([at,current.frames[at].floor,current.hp],cases[n]);
      for(const replay of [old,current]){
        engine.start(BigInt(replay.seed),index);
        for(const [i,frame] of replay.frames.entries()){
          const state=new Int32Array(engine.memory.buffer,engine.observe(),columns.scalars.length);
          for(const k of ["floor","hp","act","gold"])
            assert.equal(state[columns.scalars.indexOf(k)],frame[k]);
          if(frame.enemies)assert.equal(state[columns.scalars.indexOf("turn")],frame.turn);
          assert(!frame.manual);
          const {best}=await decide(null,null,null,frame);
          assert.equal(frame.moves[best].id,frame.chosen);
          assert.equal(engine.step(frame.chosen),Number(i===replay.frames.length-1));
          count++;
        }
        const stats=new Int32Array(engine.memory.buffer,engine.stats(),columns.ep_stats.length);
        for(const [key,value] of Object.entries({floor:finalFloor(replay),hp:replay.hp,heart_killed:+replay.win,illegal_actions:0,ascension:20}))
          assert.equal(stats[columns.ep_stats.indexOf(key)],value);
      }
    }
  }
  console.log(count,"recorded comparison decisions matched the WASM simulator");
}
// Replay both bosses' exported branch requests against WASM, byte for byte.
for(const sample of JSON.parse(readFileSync("runs/expected-search.json"))){
  const {steps}=sample;
  const {tables,columns}=JSON.parse(read("encoder.json"));
  const width=tables.reduce((n,[,dt,shape])=>n+Number(dt.at(-1))*shape.reduce((a,b)=>a*b),0);
  engine.start(BigInt(sample.seed),sample.hero??1);
  for(const a of sample.prefix)assert.equal(engine.step(a),0);
  const observe=()=>{const ptr=engine.observe();return new Uint8Array(engine.memory.buffer,ptr,width).slice()};
  const before=observe();
  for(const {request,sha256} of steps){
    const n=request.length,ptr=engine.requests(n);
    new Int32Array(engine.memory.buffer,ptr,n*3).set(request.flat());
    const data=engine.rollout();
    assert(data);
    const buffer=new Uint8Array(engine.memory.buffer,data,n*(width+4*columns.events.length+1));
    assert.equal(createHash("sha256").update(buffer).digest("hex"),sha256);
  }
  assert.deepEqual(observe(),before);
  assert.equal(engine.step(sample.chosen),0);
  console.log(steps.length,"lookahead batches matched the native simulator");
}
for(const [hero,max] of [75,66,71,68].entries()){
  engine.start(1n,hero);
  const s=new Int32Array(engine.memory.buffer,engine.observe(),80);
  assert.deepEqual([s[60],s[5]],[hero+1,max]);
}
assert.equal((await decide(null,null,null,{moves:[{},{}],scores:[-1,3]})).best,1);
engine.start(BigInt(run.seed),0);
for(const [i,f] of run.frames.entries()){
  const s = new Int32Array(engine.memory.buffer,engine.observe(),80);
  assert.equal(s[3],f.floor);
  assert.equal(s[4],f.hp);
  assert.deepEqual(f.keys,["ruby","emerald","sapphire"].filter((_,k)=>s[49+k]));
  if(f.enemies){
    checkPiles(f);
    assert.deepEqual([f.draw,f.discard,f.exhaust],Array.from(s.slice(13,16)));
  }
  for(const m of f.moves.filter(m=>m.kind==="MAP")){
    assert(run.maps[f.act][m.node][0]);
    if(m.arg>=0)assert.equal(m.arg,m.node%7);
  }
  assert.equal(engine.step(f.chosen),Number(i===run.frames.length-1));
  assert.equal(new Int32Array(engine.memory.buffer,engine.events(),4)[3],f.healed);
}
assert.equal(new Int32Array(engine.memory.buffer,engine.stats(),32)[14],run.hp);
// The worker fast-forwards the recorded decisions without re-encoding them.
// End turn instead of playing Second Wind in the last battle.
engine.start(BigInt(run.seed),0);
for(const f of run.frames.slice(0,1359))assert.equal(engine.step(f.chosen),0);
assert.equal(new Int32Array(engine.memory.buffer,engine.observe(),80)[4],run.frames[1359].hp);
assert.equal(engine.step(0),1);
assert.equal(new Int32Array(engine.memory.buffer,engine.stats(),32)[14],133);
assert.equal(run.hp,143);
const base={bank:"base"},first={parent:base,index:16,bank:"first"};
const second={parent:first,index:61,bank:"second"};
assert.deepEqual([15,16,60,61].map(i=>bankFor(second,i)),["base","first","first","second"]);
assert.equal(bankFor({parent:second,index:4,bank:"early"},16),"early");
const runBank = new Float32Array(Uint8Array.from(read("run.bin")).buffer);
const expectedRun = JSON.parse(readFileSync("runs/run-expected.json"));
assert.equal(run.frames.length,expectedRun.length);
assert.equal(run.frames[0].kind,"NEOW");
assert.equal(run.frames.at(-1).enemies[0].name,"CorruptHeart");
assert(run.frames.at(-1).effect.combat_won);
const offers = run.frames.filter(f=>f.offer);
assert.equal(offers.length,29);
assert.equal(offers.filter(f=>f.taken>=0).length,19);
assert.equal(new Set(run.frames.map(f=>f.floor)).size,57);
assert.equal(offers[0].offer[offers[0].taken],"Anger");
assert(offers.some(f=>f.taken===-1 && f.kind==="COMBAT_REWARD"));
assert(offers.some(f=>f.taken===-1 && f.kind==="CARD_REWARD"));
let matches=0;
for (const [i,f] of run.frames.entries()) {
  assert(run.inventory[f.inventory]);
  assert(f.moves.some(m=>m.id===f.chosen));
  const {values,best}=await decide(ort,session,runBank,f,v.tie);
  const expected=expectedRun[i];
  assert.equal(values.length,expected.length);
  assert(values.every((x,j)=>Math.abs(x-expected[j])<.001),`run state ${i}`);
  assert.equal(best,expected.findIndex(x=>x>=Math.max(...expected)-v.tie),`run decision ${i}`);
  if (f.moves[best].id===f.chosen) matches++;
}
assert.equal(matches,run.frames.length);
console.log("Full run",run.frames.length,"verified,",matches,"agree with recorded play");

const checks = JSON.parse(readFileSync("runs/combat-expected.json"));
const battles = JSON.parse(read("battles/index.json"));
assert.equal(battles.length, 6);
for (const {key} of battles) {
  const frames = JSON.parse(read(`battles/${key}.json`));
  const vectors = new Float32Array(Uint8Array.from(read(`battles/${key}.bin`)).buffer);
  const reachable = new Set([0]);
  assert.equal(Object.keys(frames[0].edges).length, 3);
  assert(frames[0].relics.includes("Burning Blood"));
  assert(frames[0].deck.AscendersBane === 1);
  assert.equal(frames.length, checks[key].length);
  for (const [i, frame] of frames.entries()) {
    checkPiles(frame);
    assert(reachable.has(i));
    const {values, best} = await decide(ort, session, vectors, frame, v.tie);
    const expected = checks[key][i];
    assert.equal(values.length, expected.length);
    assert(values.every((value,j)=>Math.abs(value - expected[j]) < .001), `${key} state ${i}`);
    assert.equal(best, expected.findIndex(x=>x>=Math.max(...expected)-v.tie));
    assert(frame.edges[frame.moves[best].id], `${key} missing transition at ${i}`);
    if (i) assert.equal(Object.keys(frame.edges).length, 1);
    for (const [id, edge] of Object.entries(frame.edges)) {
      assert(frame.moves.some(m=>m.id===+id));
      if (edge.result) assert(Number.isInteger(edge.hp));
      else {
        assert(edge.next > i && edge.next < frames.length);
        reachable.add(edge.next);
      }
    }
  }
  console.log(key, frames.length, "combat decisions verified");
}
