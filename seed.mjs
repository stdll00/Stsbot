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

export function simulate(seed,{decide,ort,session,tie},onProgress,signal){
  return new Promise((resolve,reject)=>{
    const worker=new Worker(new URL("./seed-worker.js?v=6",import.meta.url));
    const frames=[],inventory=[],maps={};
    let bank=new Float32Array(256*4096),size=0,previous="",lastOffer=-1;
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
            resolve([{frames,inventory,maps,hp:data.end.hp,max:data.end.max_hp,win:!!data.end.heart_killed,seed},bank.subarray(0,size)]);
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
        const {best}=await decide(ort,session,bank.subarray(0,size),f,tie);
        if(signal.aborted)return;
        const m=f.moves[best];
        f.chosen=m.id;
        if(f.map){maps[f.act]??=f.map;delete f.map}
        if(f.deck){
          const inv={deck:f.deck,relics:f.relics},s=JSON.stringify(inv);
          if(previous!==s){inventory.push(inv);previous=s}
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
        onProgress(f,frames.length);
        worker.postMessage({action:m.id});
      }catch(e){fail(e)}
    };
    worker.postMessage({seed});
  });
}
