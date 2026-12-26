import {powerDetails} from "./power.mjs?v=10";
import {simulate,parseSeed,formatSeed,finalFloor} from "./seed.mjs?v=10";
import {decide,recommendation} from "./combat.mjs?v=10";
import {modelHash,modelSearch,modelVersion,comparisonsFor,exampleSeed,examples,versionStatus} from "./versions.mjs?v=10";

// Only the last pair lives in memory. Comparisons never enter the random-run standings.
let pair,recording;
const el=id=>document.getElementById(id);

export function firstDifference(a,b){
  const count=Math.min(a.length,b.length);
  for(let i=0;i<count;i++)if(a[i].chosen!==b[i].chosen)return i;
  return -1;
}

// Only share an opening while the two releases have identical rules and weights.
export function sharedDecisions(run,version,matchingWeights){
  if(!matchingWeights)return 0;
  if(run.hero==="watcher"&&["v1.11","v1.12","v1.13"].includes(version)){
    const first=version==="v1.13"?(run.version==="v1.12"?50:0)
      :run.version==="v1.10"?53:version==="v1.12"&&run.version==="v1.11"?55:0;
    if(!first)return 0;
    const index=run.frames.findIndex(f=>f.floor>=first);
    return index===-1?run.frames.length:index;
  }
  if(version==="v1.10"){
    const heart=run.hero==="watcher"&&run.version==="v1.9.1";
    const city=["silent","defect"].includes(run.hero)&&run.version==="v1.7";
    if(!heart&&!city)return 0;
    const index=run.frames.findIndex(f=>f.floor>=(heart?56:33));
    return index===-1?run.frames.length:index;
  }
  if(version==="v1.8"&&run.version==="v1.7"&&["silent","defect","watcher"].includes(run.hero)){
    const index=run.frames.findIndex(f=>f.floor>=(run.hero==="silent"?56:55));
    return index===-1?run.frames.length:index;
  }
  if(version==="v1.9.1"&&run.version==="v1.9"&&["defect","watcher"].includes(run.hero)){
    const index=run.frames.findIndex(f=>f.floor>=55);
    return index===-1?run.frames.length:index;
  }
  if(version==="v1.9"&&run.version==="v1.7"&&["defect","watcher"].includes(run.hero)){
    const index=run.frames.findIndex(f=>f.floor>=50);
    return index===-1?run.frames.length:index;
  }
  if(version!=="v1.7")return 0;
  const common=run.hero==="silent"?["v1.3","v1.4","v1.5","v1.6"]:
    ["defect","watcher"].includes(run.hero)?["v1.2"]:[];
  if(!common.includes(run.version))return 0;
  const index=run.frames.findIndex(f=>f.floor>=33);
  return index===-1?run.frames.length:index;
}

export async function unpackExample(bytes,example,hero,version=modelVersion(hero)){
  // A server may already have decoded the gzip file.
  if(bytes[0]===0x1f&&bytes[1]===0x8b){
    const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    bytes=new Uint8Array(await new Response(stream).arrayBuffer());
  }
  const hash=new Uint8Array(await crypto.subtle.digest("SHA-256",bytes));
  if(Array.from(hash,b=>b.toString(16).padStart(2,"0")).join("")!==example.sha256)
    throw Error("Recorded comparison hash mismatch");
  const runs=JSON.parse(new TextDecoder().decode(bytes));
  if(runs.length!==2)throw Error("Expected two recorded runs");
  return runs.map((run,i)=>{
    const previous=i===0?example.from:false;
    if(run.hero!==hero||formatSeed(run.seed)!==example.seed||run.previous!==previous||
        run.version!==(previous||example.to||version)||!run.frames.length)
      throw Error("Recorded comparison version mismatch");
    // A manual fork of an archived example must keep both original policies.
    if(!previous&&example.to)run.previous=example.to;
    return [run,new Float32Array()];
  });
}

// Sample only the first observation on each floor, just like the published benchmark.
function resources(pair,watch){
  const detail=document.createElement("details");
  detail.className="matchResources";
  const heading=document.createElement("summary");
  heading.textContent="階ごとのHP・デッキ枚数・ポーションを比べる";
  const tabs=document.createElement("div");
  tabs.className="benchSets";
  tabs.setAttribute("role","group");
  tabs.setAttribute("aria-label","比較する持ち物とHP");
  const table=document.createElement("table"),header=table.createTHead().insertRow();
  const body=table.createTBody();
  for(const text of ["到達時",...pair.map(([run])=>run.version)]){
    const th=document.createElement("th");
    th.scope="col";
    th.textContent=text;
    header.append(th);
  }
  const cells=[];
  for(const [floor,label] of [[50,"ボス1"],[51,"ボス2"],[53,"休憩所"],[54,"商人"],[55,"矛と盾"],[56,"心臓"]]){
    const row=body.insertRow(),th=document.createElement("th");
    th.textContent=label;
    th.scope="row";
    row.append(th);
    for(const [run,bank] of pair){
      const cell=row.insertCell(),at=run.frames.findIndex(f=>f.floor===floor);
      if(at<0){
        cell.textContent="—";
        continue;
      }
      const f=run.frames[at],jump=document.createElement("button");
      const size=Object.values(run.inventory[f.inventory].deck).reduce((sum,n)=>sum+n,0);
      jump.type="button";
      jump.onclick=()=>watch([run,bank,at]);
      cell.append(jump);
      cells.push({jump,label:run.version+" "+floor+"階 "+label,values:["HP "+f.hp,size+"枚",f.potions.length+"本"]});
    }
  }
  ["HP","デッキ","ポーション"].forEach((text,i)=>{
    const btn=document.createElement("button");
    btn.type="button";
    btn.textContent=text;
    btn.onclick=()=>{
      for(const b of tabs.children)b.setAttribute("aria-pressed",String(b===btn));
      for(const {jump,label,values} of cells){
        jump.textContent=values[i];
        jump.setAttribute("aria-label",label+" "+text+" "+values[i]+" の場面を見る");
      }
    };
    tabs.append(btn);
  });
  const hint=document.createElement("small");
  hint.textContent="数値を押すとその階の最初の手に移動します。— は未到達です。";
  detail.append(heading,tabs,table,hint);
  tabs.firstElementChild.click();
  return detail;
}

export function mountComparison(root,heroes,watch,lock,loadIron,combatLabel){
  const available=Object.keys(heroes).filter(hero=>modelVersion(hero,true));
  if(!available.length)return ()=>{};
  root.hidden=false;
  root.innerHTML=`
    <div class="matchHeader">
      <h2>同じシードで新旧モデルを比較</h2>
      <span id="matchVersions"></span>
    </div>
    <div id="matchLibrary" hidden>
      <p>保存済みの比較をすぐ見る</p>
      <div id="matchSamples"></div>
    </div>
    <form id="matchForm">
      <select id="matchHero" aria-label="比較するキャラクター"></select>
      <select id="matchFrom" aria-label="比較するバージョン" hidden></select>
      <input id="matchSeed" aria-label="比較するシード" maxlength="13" placeholder="空欄ならランダム" autocomplete="off" spellcheck="false">
      <button id="matchExample" type="button">終盤の例を入力</button>
      <button id="matchStart">端末で比較する</button>
      <button id="matchStop" type="button" hidden>中止</button>
    </form>
    <p id="matchStatus" role="status"></p>
    <div id="matchResult" hidden></div>`;
  const hero=el("matchHero"),seed=el("matchSeed"),start=el("matchStart"),stop=el("matchStop");
  const status=el("matchStatus"),result=el("matchResult"),example=el("matchExample");
  const from=el("matchFrom"),library=el("matchLibrary"),samples=el("matchSamples");
  for(const h of available)hero.add(new Option(heroes[h],h));
  let controller;
  let options;
  const selected=()=>options[from.selectedIndex];
  const baseline=()=>selected().from;
  const trial=()=>selected().to;
  function selectPair(old,now){
    const target=options.find(o=>o.from===old&&o.to===now);
    from.value=target?.key??old;
  }
  function comparisonOptions(){
    options=comparisonsFor(hero.value);
    from.replaceChildren(...options.map(o=>new Option(o.label,o.key)));
    from.hidden=from.options.length<2;
    const saved=examples(hero.value);
    library.hidden=!saved.length;
    samples.replaceChildren();
    for(const item of saved){
      const button=document.createElement("button");
      button.type="button";
      button.dataset.seed=item.id??item.seed;
      button.onclick=()=>compare(item);
      const version=document.createElement("small");
      version.textContent=item.from+" → "+(item.to??modelVersion(hero.value));
      button.append(version,item.label);
      samples.append(button);
    }
  }
  function ready(){
    el("matchVersions").textContent=baseline()+" → "+(trial()||modelVersion(hero.value));
    start.textContent="端末で比較する";
    example.hidden=!library.hidden||!exampleSeed(hero.value);
    for(const b of samples.children)b.setAttribute("aria-pressed","false");
    const {kind}=selected();
    const test=modelSearch(hero.value,trial());
    const budget=hero.value==="watcher"?test?.heart:test?.city;
    status.textContent=kind==="stance"?
      "猪突猛進や平静に入るカードを、組み合わせが完成する前から検討します。両版をネオーから計算します。":
      kind==="power"?
      (hero.value==="silent"?"残像の2枚目と捨て札の組み合わせを優先。":"小さなデッキで平静と憤怒を往復できる組み合わせを優先。")+"ネオーから両版を計算します。":
      kind==="retrained"?
        "49階までの行動は共通です。v1.13 は50・51階のボス連戦で、追加学習したモデルを使います。"
        :kind==="balance"?"54階までの行動は共通です。v1.12 は55階でのHPとポーションの評価を v1.10 と同じ重みに戻します。"
        :kind==="deck"?"v1.10 と同じ戦い方で、休憩所と店の判断だけを変更します。最初に差が出るのは53階以降です。"
        :kind==="supplies"?
      "52階までは同じ行動です。v1.11 は休憩所や店で矛と盾の戦いを先読みし、心臓戦に残せるHPを重視します。比較結果は戦績に含めません。"
      :kind==="horizon"?
      `v1.10 は${hero.value==="watcher"?"56階の心臓戦":"33階のボス戦"}で、${budget.trials}通りの山札を使い${budget.turns}ターン先まで読みます。そこまでの行動は共通です。比較結果は戦績に含めません。`
      :kind==="combined"?"両版とも連戦を先読み。v1.9.1 は55階から4通りの山札で2ターン先まで読みます。比較結果は戦績に含めません。"
      :kind==="double"?`検証版は50・51階のボス戦で、連戦を突破できるかを${modelSearch(hero.value,trial()).double.turns}ターン先まで読みます。49階までの行動は共通です。比較結果は戦績に含めません。`
      :trial()?`検証版は${modelSearch(hero.value,trial()).final.first}階から先読みを強化。そこまでの行動は共通です。比較結果は戦績に含めません。`
      :modelSearch(hero.value)?.city&&modelHash(hero.value)===modelHash(hero.value,from.value)
      ?"32階までの共通部分は一度だけ計算します。終盤まで進むと1分以上かかる場合があります。比較結果は戦績に含めません。"
      :"ネオーから2ランを計算します。比較結果は戦績に含めません。";
    result.hidden=true;
  }
  function show(){
    const [old,now]=pair.map(([run])=>run);
    const enhanced=["v1.14","v1.15"].includes(now.version);
    const actFour=enhanced||["v1.11","v1.12","v1.13"].includes(now.version);
    const at=firstDifference(old.frames,now.frames);
    el("matchVersions").textContent=old.version+" → "+now.version;
    const early=sharedDecisions(old,now.version,modelHash(old.hero,old.version)===modelHash(now.hero,now.version))===old.frames.length;
    const same=early?"同じ行動をとる区間で終了":"最後まで同じ行動";
    const where=at<0?same:`最初に手が分かれたのは${old.frames[at].floor===0?"ネオー":old.frames[at].floor+"階"}（${at+1}手目）`;
    status.textContent=`${recording?"保存済み":"端末で計算"}　${heroes[now.hero]}　${formatSeed(now.seed)}　·　${where}`;
    if(recording){
      if(recording.to&&!trial())start.textContent="公開版と比較する";
      const detail=document.createElement("span");
      detail.textContent=recording.detail;
      status.append(detail);
      for(const b of samples.children){
        const selected=b.dataset.seed===(recording.id??recording.seed);
        b.setAttribute("aria-pressed",String(selected));
        if(selected)samples.scrollTop+=b.getBoundingClientRect().top-samples.getBoundingClientRect().top;
      }
    }
    result.replaceChildren();
    if(actFour&&old.frames.some(f=>f.floor===50))result.append(resources(pair,watch));
    for(const [i,[run,bank]] of pair.entries()){
      const end=run.frames.at(-1),floor=finalFloor(run);
      const row=document.createElement("div");
      const firstKey=run.frames.findIndex(frame=>frame.keyGuard);
      const boss=run.frames.findIndex(frame=>frame.floor===33&&frame.enemies?.length);
      const searched=run.frames.filter(frame=>frame.search?.trials);
      const changed=searched.filter(frame=>frame.search.changed).length;
      row.innerHTML=`<div><b>${versionStatus(run.hero,run.version)} ${run.version}</b>
        <strong>${run.win?"心臓撃破":floor+"階"}</strong></div>
        <div class="floorTrack"><i style="width:${100*Math.min(56,floor)/56}%"></i></div>
        <small>Act ${end.act} ・ ${run.frames.length}手 ・ 鍵${end.keys.length}本</small>
        ${run.hero==="ironclad"&&run.version===modelVersion(run.hero)?`<small>即敗北を回避 ${run.frames.filter(f=>f.rescue).length}回 ・ 鍵を優先 ${run.frames.filter(f=>f.keyGuard).length}回</small>`:""}
        ${modelSearch(now.hero)?.city&&!early?`<small class="matchSearch">${searched.length?`先読み ${searched.length}回 <span>推奨変更 ${changed}回</span>`:"先読みなし"}</small>`:""}
        <div class="matchTools"></div>`;
      const fork=run.frames[at];
      if(actFour&&run.frames.some(f=>f.floor>=50)){
        const heart=run.frames.find(f=>f.floor===56);
        const hp=document.createElement("div");
        hp.className="matchHp";
        hp.textContent=heart?"心臓戦開始":"心臓戦に未到達";
        if(heart)hp.append(document.createElement("br"),"HP "+heart.hp+" / "+heart.max);
        row.querySelector(".matchTools").before(hp);
      }
      if(enhanced){
        const heart=run.frames.filter(f=>f.floor===56);
        const inv=run.inventory[(heart[0]??end).inventory];
        row.querySelector(".matchTools").before(powerDetails(run.hero,inv,heart));
      }
      const prep=fork&&(enhanced||[53,54].includes(fork.floor)&&actFour);
      if((fork?.enemies?.length||prep)&&combatLabel){
        const move=fork.moves.find(m=>m.id===fork.chosen);
        if(move&&(prep||move.name||["END_TURN","SKIP","CONFIRM"].includes(move.verb))){
          const note=document.createElement("div");
          note.className="matchMove";
          const label=document.createElement("small"),name=document.createElement("b");
          const place={SHOP:"商人",CAMPFIRE:"休憩所",CARD_REWARD:"カード報酬",DECK_SELECT:fork.purpose==="UPGRADE"?"強化するカード":fork.purpose==="REMOVE"?"削除するカード":"カード選択"};
          label.textContent=fork.floor+"階 ・ "+(prep?(place[fork.kind]??"準備"):fork.turn+"ターン目の選択");
          name.textContent=combatLabel(move,fork);
          note.append(label,name);
          if(fork.search?.stancePlan)note.append(document.createElement("br"),recommendation(fork));
          row.querySelector(".matchTools").before(note);
        }
      }
      const visited=new Set();
      function shortcut(index,label){
        if(index<0||visited.has(index))return;
        visited.add(index);
        const jump=document.createElement("button");
        jump.type="button";
        jump.textContent=label+" →";
        jump.onclick=()=>watch([run,bank,index]);
        row.querySelector(".matchTools").append(jump);
      }
      shortcut(Math.max(at,0),at<0?"最初から見る":"分岐点から見る");
      shortcut(boss,"33階のボス戦");
      const elite=run.frames.findIndex(f=>!f.city&&f.search?.encounter&&f.search.trials);
      const offer=run.frames.findIndex(f=>f.deckGuide);
      if(offer>=0)shortcut(offer,run.frames[offer].floor+"階の"+(run.frames[offer].kind==="CAMPFIRE"?"休憩":"報酬"));
      if(elite>=0)shortcut(elite,run.frames[elite].floor+"階のエリート戦");
      for(const [floor,label] of [[50,"50階のボス"],[51,"51階のボス"],[53,"53階の休憩所"],[54,"54階の商人"],[55,"矛と盾"],[56,"心臓戦"]]){
        const preparation=floor===53||floor===54;
        if(preparation&&!actFour)continue;
        shortcut(run.frames.findIndex(f=>f.floor===floor&&(preparation?f.moves.length>1:f.enemies?.length)),label);
      }
      if(run.win)shortcut(run.frames.length-1,"撃破の手");
      const rescue=run.frames.findIndex(f=>f.rescue);
      if(rescue>=0)shortcut(rescue,run.frames[rescue].floor+"階の生存判断");
      if(firstKey>=0)shortcut(firstKey,run.frames[firstKey].floor+"階の鍵判断");
      result.append(row);
    }
    result.hidden=false;
    if(recording&&actFour&&status.getBoundingClientRect().bottom>innerHeight){
      status.scrollIntoView({block:"start"});
    }
  }
  function setBusy(on){
    hero.disabled=from.disabled=seed.disabled=example.disabled=start.hidden=library.inert=on;
    stop.hidden=!on;
    if(on)result.hidden=true;
    lock(on);
  }
  async function calculate(code,signal){
    const next=[];
    const model=hero.value==="ironclad"?await loadIron():{};
    if(signal.aborted)return;
    // Only keep one Pyodide worker running at a time, including on mobile.
    for(const [i,previous] of [baseline(),trial()||false].entries()){
      const label=`${i+1}/2　${modelVersion(hero.value,previous)}`;
      status.textContent=label+" を準備中…";
      let opening;
      if(i){
        const [run,bank]=next[0],version=modelVersion(hero.value,previous);
        const index=sharedDecisions(run,version,modelHash(hero.value,previous)===modelHash(hero.value,baseline()));
        if(index===run.frames.length){
          next.push([{...run,previous,version},bank]);
          break;
        }
        if(index)opening={run,index};
      }
      let searches=0;
      const output=await simulate(code,{...model,decide,previous,opening},(frame,n)=>{
        if(frame.search?.trials)searches++;
        const progress=searches?`　先読み ${searches}回`:"";
        status.textContent=`${label}　Act ${frame.act}・${frame.floor}階　HP ${frame.hp}/${frame.max}　${n}手${progress}`;
      },signal,null,hero.value);
      if(signal.aborted)return;
      next.push(output);
    }
    return next;
  }
  async function compare(item){
    if(controller)return;
    if(item){
      selectPair(item.from,item.to);
      seed.value=item.seed;
    }
    ready();
    let code;
    try{
      code=seed.value.trim()?parseSeed(seed.value):String(crypto.getRandomValues(new BigUint64Array(1))[0]);
    }catch(error){status.textContent=error.message;return}
    seed.value=formatSeed(code);
    const task=controller=new AbortController();
    setBusy(true);
    try{
      let next;
      if(item){
        status.textContent="保存済みの2ランを読み込み中…";
        const url=`match-${item.id??item.seed}.json.gz?v=${item.sha256}`;
        const {signal}=task;
        let res=await fetch(url,{signal});
        if([502,503,504].includes(res.status)){
          status.textContent="一時的な通信エラーです。比較データを再取得します…";
          await new Promise(resolve=>setTimeout(resolve,600));
          signal.throwIfAborted();
          res=await fetch(url,{signal,cache:"reload"});
        }
        if(!res.ok)throw Error("Missing recorded comparison");
        next=await unpackExample(new Uint8Array(await res.arrayBuffer()),item,hero.value);
      }else next=await calculate(code,task.signal);
      if(task.signal.aborted)return;
      pair=next;
      recording=item;
      show();
      if(item)history.replaceState(null,"","#compare/"+(item.id??item.seed));
      else resetLink();
    }catch(error){
      if(task.signal.aborted)status.textContent="比較を中止しました。";
      else{
        console.error(error);
        status.textContent=item?"記録を読み込めませんでした。同じシードで「端末で比較する」を試せます。":"比較に失敗しました。通信環境を確認して再試行してください。";
      }
    }finally{
      if(controller===task){controller=null;setBusy(false)}
    }
  }
  function resetLink(){
    if(location.hash.startsWith("#compare/"))history.replaceState(null,"","#compare");
  }
  function reset(){resetLink();ready()}
  seed.oninput=reset;
  hero.onchange=()=>{comparisonOptions();reset()};
  from.onchange=reset;
  example.onclick=()=>{
    seed.value=exampleSeed(hero.value);
    reset();
    status.textContent="公開版が終盤まで進んだシードをセットしました。端末によって結果が変わる場合があります。";
  };
  stop.onclick=()=>controller?.abort();
  el("matchForm").onsubmit=e=>{e.preventDefault();compare()};
  const linkedHero=available.find(h=>examples(h).some(item=>location.hash==="#compare/"+(item.id??item.seed)));
  const linked=linkedHero&&examples(linkedHero).find(item=>location.hash==="#compare/"+(item.id??item.seed));
  if(linked)hero.value=linkedHero;
  else if(pair){
    hero.value=pair[0][0].hero;
    seed.value=formatSeed(pair[0][0].seed);
  }else if(available.includes("silent"))hero.value="silent";
  comparisonOptions();
  if(pair&&!linked)selectPair(pair[0][0].version,pair[1][0].version);
  ready();
  if(linked)compare(linked);
  else if(pair)show();
  return ()=>{controller?.abort();controller=null};
}
