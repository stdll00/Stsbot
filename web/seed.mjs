import {modelHash,modelSearch,modelVersion} from "./versions.mjs?v=10";

const alphabet="0123456789ABCDEFGHIJKLMNPQRSTUVWXYZ";
export function parseSeed(value){
  const code=value.trim().toUpperCase().replaceAll("O","0");
  if(!/^[A-Z0-9]{1,13}$/.test(code))throw Error("シードは半角英数字で1〜13文字です。");
  let seed=0n;
  for(const c of code)seed=seed*35n+BigInt(alphabet.indexOf(c));
  if(seed>=1n<<64n)throw Error("シードが64ビットの範囲を超えています。");
  return String(seed);
}
export function formatSeed(value){
  let seed=BigInt(value),code="";
  do{code=alphabet[Number(seed%35n)]+code;seed/=35n}while(seed);
  return code;
}

// Before v1.7 a saved run only retained the last decision floor. The Heart
// is fought on floor 56 and a victory advances the simulator to floor 57.
export function finalFloor(run){
  return run.endFloor??(run.win?57:run.frames.at(-1).floor);
}

export function simulate(seed,{decide,ort,session,tie,onDecision,previous=false,opening},onProgress,signal,fork,hero=fork?.run.hero??"ironclad"){
  return new Promise((resolve,reject)=>{
    const old=fork?fork.run.version??fork.run.previous??false:previous;
    const version=modelVersion(hero,old),sha256=modelHash(hero,old);
    if(old&&(!version||!sha256))throw Error("Missing previous model");
    const source=fork??opening;
    if(source&&(source.run.hero!==hero||source.run.seed!==seed))throw Error("Replay seed or character mismatch");
    const frames=source?source.run.frames.slice(0,source.index):[];
    const inventory=source?source.run.inventory.slice(0,(frames.at(-1)?.inventory??-1)+1):[];
    const maps={};
    for(const f of frames)if(f.kind==="MAP"&&source.run.maps[f.act])maps[f.act]=source.run.maps[f.act];
    const worker=new Worker(new URL("./seed-worker.js?v=10",import.meta.url));
    let bank=new Float32Array(256*512),size=0,lastInventory=JSON.stringify(inventory.at(-1));
    let lastOffer=frames.findLast(f=>f.offer)?.floor??-1;
    const close=()=>{signal.removeEventListener("abort",abort);worker.terminate()};
    const fail=e=>{close();reject(e)};
    const abort=()=>fail(new DOMException("Cancelled","AbortError"));
    signal.addEventListener("abort",abort,{once:true});
    worker.onerror=e=>fail(Error(e.message));
    worker.onmessage=async ({data})=>{
      try{
        if(data.error)throw Error(data.error);
        if(data.events){
          const f=frames.at(-1),e=data.events;
          f.healed=e.hp_healed;
          if(f.enemies)f.effect=e;
          if(data.end){
            close();
            resolve([{frames,inventory,maps,endFloor:data.end.floor,hp:data.end.hp,max:data.end.max_hp,win:!!data.end.heart_killed,seed,hero,version,previous:old},new Float32Array()]);
          }
          return;
        }
        const {frame:f,extra}=data;
        const vectors=new Float32Array(extra.buffer,extra.byteOffset,extra.byteLength/4);
        if(size+vectors.length>bank.length){
          const bigger=new Float32Array(bank.length*2);
          bigger.set(bank);
          bank=bigger;
        }
        bank.set(vectors,size);
        size+=vectors.length;
        const {best,values}=await decide(ort,session,bank.subarray(0,size),f,tie);
        if(signal.aborted)return;
        // Cache the original Ironclad logits for instant playback and manual review.
        // Only fresh decisions need the ONNX input vectors and the restricted ranking.
        if(!f.scores){
          f.scores=values;
          f.tie=tie;
          delete f.refs;
          delete f.links;
          delete f.protection;
        }
        let action;
        if(source&&frames.length===source.index){
          const expected=source.run.frames[source.index];
          if(["kind","act","floor","hp","gold","turn"].some(k=>f[k]!==expected[k])||
             f.moves.map(m=>m.id).join()!==expected.moves.map(m=>m.id).join()){
            throw Error("Replay state mismatch");
          }
          action=fork?.action;
        }else if(fork||onDecision){
          action=await (fork?.choose??onDecision)(f,values,best,frames.length,{frames,inventory,maps});
          if(signal.aborted)return;
        }
        const m=action==null?f.moves[best]:f.moves.find(m=>m.id===action);
        if(!m)throw Error("Unavailable action");
        if(action!=null)f.manual=true;
        f.chosen=m.id;
        if(f.map){maps[f.act]??=f.map;delete f.map}
        if(f.deck){
          const inv={deck:f.deck,relics:f.relics},s=JSON.stringify(inv);
          if(lastInventory!==s){inventory.push(inv);lastInventory=s}
          if(f.cards.length && ((f.kind==="CARD_REWARD" && (["SELECT_CARD","SKIP"].includes(m.verb)||m.kind==="SINGING_BOWL")) ||
            (f.kind==="COMBAT_REWARD" && m.verb==="CONFIRM" && lastOffer!==f.floor))){
            f.offer=f.cards;
            f.taken=m.verb==="SELECT_CARD"?m.source-10:-1;
            lastOffer=f.floor;
          }
          delete f.deck;delete f.relics;delete f.cards;
        }
        f.inventory=inventory.length-1;
        frames.push(f);
        onProgress(f,frames.length,{frames,inventory});
        worker.postMessage({action:m.id});
      }catch(e){fail(e)}
    };
    const search=modelSearch(hero,old);
    const pair=frames.find(f=>f.floor===50)?.search?.pair;
    const encounter=frames.findLast(f=>f.search?.encounter)?.search.encounter;
    worker.postMessage({seed,hero,sha256,search:search&&{...search,pair,encounter},previous:sha256!==modelHash(hero),prefix:frames.map(f=>f.chosen)});
  });
}
