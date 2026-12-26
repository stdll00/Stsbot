import {powerDetails} from "./power.mjs?v=10";
import {mountLive} from "./live.mjs?v=10";
import {recommendation} from "./combat.mjs?v=10";
import {heroOptions,heroes,recordRun,takePreview} from "./stats.mjs?v=10";
import {modelVersion,versionStatus} from "./versions.mjs?v=10";
import {mountFork} from "./fork.mjs?v=10";
import {mountJournal,outcome} from "./journal.mjs?v=7";
import {eventName,eventChoice} from "./events.mjs?v=6";
import {routeView,recovery} from "./route.mjs?v=7";
import {parseSeed,formatSeed,simulate,finalFloor} from "./seed.mjs?v=10";
const rooms = {MONSTER:"通常戦",ELITE:"エリート",EMERALD:"強化エリート",SHOP:"商人",EVENT:"？マス",TREASURE:"宝箱",BOSS:"ボス",REST:"休憩所"};
const screens = {MATCH_GAME:"神経衰弱",CHEST:"宝箱",NEOW:"ネオーのボーナス",MAP:"ルート選択",EVENT:"イベント",COMBAT_REWARD:"報酬",CARD_REWARD:"カード報酬",BOSS_RELIC:"ボスレリック",SHOP:"商人",CAMPFIRE:"休憩所",DECK_SELECT:"カード選択"};

const actions = {LiftOption:"筋力を上げる",TokeOption:"カード削除",DigOption:"発掘",CHEST:"宝箱を開ける",SINGING_BOWL:"カードの代わりに最大HPを増やす",RestOption:"休憩",SmithOption:"鍛冶",RecallOption:"思い出す",SAPPHIRE_KEY:"青い鍵",EMERALD_KEY:"緑の鍵",CARD:"カード報酬を開く",SHOP:"店に入る",SHOP_PURGE:"カード削除"};
const purposes = {REMOVE:"削除",UPGRADE:"強化",TRANSFORM:"変化",DUPLICATE:"複製"};
const selected = f=>f.moves.find(m=>m.id===f.chosen);
const skipped = (f,jp)=>f.offer.filter((_,i)=>i!==f.taken).map(jp).join("、");
const count = deck=>Object.values(deck).reduce((a,b)=>a+b,0);


export function choiceLabel(m,f,jp,potions,gifts={},costs={}){
  const item=potions[m.name]??jp(m.name);
  if(m.verb==="USE_POTION")return item+"を使う";
  if(m.verb==="DISCARD_POTION")return item+"を捨てる";
  if(m.verb==="CONFIRM")return f.kind==="COMBAT_REWARD"?(f.offer?"全スキップ":"報酬を終える"):f.kind==="DECK_SELECT"?"確定":"先へ進む";
  if(m.verb==="SKIP")return f.kind==="SHOP"?"店を出る":f.offer?"全スキップ":"スキップ";
  if(m.verb==="SELECT_CARD")return f.kind==="SHOP"?item+"を購入":item;
  switch(m.kind){
    case "NEOW": return m.name?(gifts[m.name]?.[0]??m.name)+(m.cost==="NONE"?"":" ／ "+(costs[m.cost]??m.cost)):"先へ進む";
    case "MAP": return rooms[m.name]+(m.arg>=0?"（左から"+(m.arg+1)+"列目）":"");
    case "EVENT":return eventChoice(m,f,jp,potions);
    case "MATCH_SLOT":return (m.source+1)+"枚目をめくる"+(item?"（"+item+"）":"");
    case "GOLD":case "STOLEN_GOLD":return m.arg+" Gを回収";
    case "CAMPFIRE":return actions[m.name]??m.name;
    case "SHOP_RELIC": case "SHOP_POTION":return item+" ／ "+m.arg+" G";
    case "SHOP_PURGE":return actions[m.kind]+" ／ "+m.arg+" G";
    default:return actions[m.kind]??(item||"選択肢 "+(m.source+1));
  }
}

export function mountRun(root,helpers) {
  const {ort,session,tie,jp,fetchFile,gifts,costs,el,label,board,pileButton,showPile,cardView,ranking,equipment,decide,changes,numberEnemies,enemyName,potions,animate,cancel}=helpers;
  let data,frames,scores,offers,starts,position=0,playing=true,busy=true,timer,version=0;
  let journey,controller,original,highlight;
  root.insertAdjacentHTML("afterbegin",`<form id="seedForm">
    <select id="runHero" aria-label="キャラクター">${heroOptions}</select>
    <label>シード <input id="seedCode" maxlength="13" autocomplete="off" spellcheck="false" required></label>
    <button id="analyzeSeed" disabled>AIで実行</button>
    <button id="liveSeed" disabled>自分で開始</button>
    <button type="button" id="randomSeed" disabled>ランダムで実行</button>
    <button type="button" id="copySeed">コピー</button>
    <button type="button" id="defaultSeed" disabled>初期ラン</button><button type="button" id="stopSeed" hidden>中止</button>
    <small id="seedNote" role="status"></small>
    <div id="progressRun" hidden><progress id="progressBar" max="56"></progress><span id="progressText"></span></div></form>`);
  for(const option of el("runHero").options){
    const tag=modelVersion(option.value);
    if(tag)option.label=option.text+" "+tag;
  }
  el("route").innerHTML=`<div id="runStats">ネオーからのランを読み込み中…</div>
    <input type="range" min="0" value="0" id="scrub" aria-label="ランの再生位置" disabled>
    <label><input id="onlyOffers" type="checkbox" disabled>報酬だけ</label>`;
  el("runStats").onclick=showPile;
  el("hand").innerText="初回は約13 MBのランデータを読み込みます。";
  const pause=()=>{playing=false;schedule()};
  const fork=mountFork(helpers,{
    name,title,jump,pause,
    install:(run,i)=>install(run,null,i)
  });
  function intervene(action){
    if(!busy&&scores&&frames?.[position]?.moves.length>1){
      fork.open(position,scores.values,scores.best,action);
    }
  }
  el("intervene").onclick=()=>{
    const f=frames[position];
    if(!f.enemies&&!f.offer)return intervene();
    pause();
    if(el("inlineHint"))return;
    const board=root.querySelector(".battle-screen");
    board.insertAdjacentHTML("afterbegin",`<div id="inlineHint">${f.offer?"カードを取得するかスキップしてください。":"手札や評価欄から選択してください。対象が複数なら敵を押します。"}
      <button>閉じる</button></div>`);
    el("inlineHint").querySelector("button").onclick=()=>el("inlineHint").remove();
    board.scrollIntoView({block:"nearest"});
  };
  el("ranking").onclick=e=>{
    const b=e.target.closest("[data-action]:enabled");
    if(b){
      if(frames[position]?.enemies||frames[position]?.offer)direct(+b.dataset.action);
      else intervene(+b.dataset.action);
    }
  };
  const live=mountLive(root,helpers,{name,title,rooms,pause});
  function direct(action,card){
    el("inlineHint")?.remove();
    if(!busy&&scores&&!controller)fork.direct(position,action,live,card);
  }
  async function visit(i,action){
    if(controller)return;
    el("onlyOffers").checked=false;
    await show(i,false);
    if(position===i&&action!=null)intervene(action);
  }
  function name(m,f) {
    return f.enemies?label(m,f):choiceLabel(m,f,jp,potions,gifts,costs);
  }
  function title(f) {
    if(f.enemies)return [...new Set(f.enemies.map(e=>enemyName(e).replace(/[①②③④⑤]/g,"")))].join("・");
    if(f.offer)return "カード報酬";
    if(f.kind==="EVENT")return eventName(f.event||f.moves.find(m=>m.kind==="EVENT")?.name);
    if(f.kind==="DECK_SELECT"&&purposes[f.purpose])return "カードの"+purposes[f.purpose];
    return screens[f.kind]??f.kind;
  }
  function delta(i){
    const f=frames[i],next=frames[i+1];
    if(f.effect)return (f.effect.combat_won?"勝利　":"")+changes(f.effect);
    if(!next)return "";
    const result=outcome(data,i,jp,potions);
    return f.kind==="CAMPFIRE"||f.healed?recovery(frames,i,data)+"　"+result.replace(/回復 (?:\+)?\d+/,""):result;
  }
  function renderChoice(i,f,move) {
    const offer=f.offer;
    const next=frames[i+1]??f;
    const victory=frames[i-1]?.effect?.combat_won;
    const context=offer?(f.taken<0?(f.kind==="COMBAT_REWARD"?"報酬を開かずに立ち去る":"すべて見送り"):"1枚を取得"):
      victory?"戦闘勝利":f.kind==="MAP"&&next.floor>f.floor?"次は "+next.floor+" 階":"Act "+f.act+"　"+f.floor+" 階";
    el("arena").onclick=null;
    el("arena").onkeydown=null;
    if(move.kind==="MAP"){
      const choices=f.moves.filter(m=>m.kind==="MAP");
      const alt=choices.filter(m=>m!==move);
      el("arena").innerHTML=`<div class="routeScene"><small>Act ${f.act}　${next.floor}階へ</small>
        <h2>${journey.where(move)}</h2>${journey.graph(f.act,i,true)}
        <span>金色が選んだマス　・　下から上へ進む</span></div>`;
      el("hand").innerHTML=`<div class="hand-head"><b>到着　${title(next)}</b><small>HP ${next.hp} / ${next.max}</small></div>
        <div class="routeOptions">${alt.length?alt.map(m=>`<button data-road="${m.id}">${journey.where(m)}を試す</button>`).join(""):"一本道"}<button id="expandMap">全体図 ↗</button></div>`;
      el("arena").onclick=journey.activate;
      el("arena").onkeydown=journey.key;
      for(const b of el("hand").querySelectorAll("[data-road]"))b.onclick=()=>intervene(+b.dataset.road);
      el("expandMap").onclick=()=>el("showTrail").click();
      return;
    }
    const rows=offer?offer.map((id,j)=>[jp(id),f.taken===j]):f.moves.map(m=>[name(m,f),m===move]);
    el("arena").innerHTML=`<div class="scene"><small>${context}</small><h2>${title(f)}</h2>
      <div class="choices-run ${offer?"offer-run":""}">${rows.map(([text,on],j)=>`<div class="${on?"accepted":"passed"}">
        <span>${on?(offer?"✓ 取得":"✓ 選択"):offer?"見送り":"候補"}</span>${offer?cardView({name:offer[j]}):`<b>${text}</b>`}</div>`).join("")}</div>
      </div>`;
    const list=el("arena").querySelector(".choices-run"),picked=list.querySelector(".accepted");
    if(!offer)[...list.children].forEach((node,j)=>{
      const m=f.moves[j];
      if(!m||m===move)return;
      node.tabIndex=0;
      node.setAttribute("role","button");
      node.setAttribute("aria-label",name(m,f)+"を試す");
      node.title="この手に介入";
      node.onclick=()=>intervene(m.id);
      node.onkeydown=e=>{
        if(e.key==="Enter"||e.key===" "){e.preventDefault();node.click()}
      };
    });
    if(picked)list.scrollTop=picked.offsetTop-(list.clientHeight-picked.offsetHeight)/2;
    let detail=delta(i);
    if(offer)detail="見送り　"+skipped(f,jp)+(move.kind==="SINGING_BOWL"?"　"+detail:"");
    else if(!detail && i)detail=delta(i-1);
    el("hand").innerHTML=`<div class="hand-head"><b>HP ${f.hp} / ${f.max}</b><small>${f.gold} G　デッキ ${count(data.inventory[f.inventory].deck)} 枚</small></div>
      <div class="consequence">${detail||"デッキとレリックは下の欄で確認できます。"}</div>`;
  }
  function renderHistory(i) {
    let html="";
    for(let j=i-1;j>=Math.max(0,i-50);j--){
      const f=frames[j],m=selected(f);
      if(!f.enemies&&!f.offer&&!f.healed&&f.moves.length===1&&m.verb==="CONFIRM")continue;
      html+=`<button data-step="${j}"><small>${f.floor}階${f.turn?" T"+f.turn:""}</small><b>${f.manual?"介入　":""}${name(m,f)}</b><small>${f.offer?"見送り　"+skipped(f,jp):delta(j)}</small></button>`;
    }
    el("history").innerHTML=html||"ネオーからスタート";
    el("history").scrollTop=0;
  }
  const rewardsOnly=()=>el("onlyOffers").checked;
  function neighbor(direction){
    return direction>0?offers.find(i=>i>position):offers.findLast(i=>i<position);
  }
  function controls(){
    const done=frames&&position===frames.length;
    const end=done||(frames&&rewardsOnly()&&neighbor(1)==null);
    el("restart").disabled=el("playback").disabled=!frames;
    el("intervene").disabled=busy||!(frames?.[position]?.moves.length>1);
    el("intervene").title=el("intervene").disabled?"複数の候補がある手で介入できます":"別の手を試す";
    el("ranking").inert=busy||done;
    el("prev").disabled=busy||!position||(rewardsOnly()&&neighbor(-1)==null);
    el("step").disabled=busy||end;
    el("rewardPrev").disabled=!offers||neighbor(-1)==null;
    el("rewardNext").disabled=!offers||neighbor(1)==null;
    el("playback").textContent=end?"↺ 再生":playing?"Ⅱ 一時停止":"▶ 再生";
    root.classList.toggle("paused",!playing);
    el("status").textContent=!frames?"準備中":done?"ラン終了":busy?"推論中":playing?"端末内で推論・再生中":"一時停止中";
  }
  function schedule(){
    clearTimeout(timer);
    if(frames&&rewardsOnly()&&neighbor(1)==null)playing=false;
    controls();
    if(!playing||busy)return;
    const f=frames[position];
    const wait=f.offer?5400:f.enemies?1450:f.moves.length===1?800:3500;
    timer=setTimeout(()=>advance(true),wait/Number(el("speed").value));
  }
  function fail(e) {
    console.error(e);
    clearTimeout(timer);
    playing=false;
    busy=true;
    controls();
    el("status").textContent="再生停止";
    el("nextMove").innerHTML='データの読み込みか推論に失敗しました。<button id="retryRun">再試行</button>';
    el("retryRun").onclick=()=>frames?show(position,false):load();
  }
  function stats(f,i){
    journey.update(i);
    el("floorJump").value=starts.get(f.floor);
    el("scrub").value=i;
    const inv=data.inventory[f.inventory];
    el("runStats").innerHTML=`<b>${heroes[root.dataset.hero]} ${data.version??modelVersion(root.dataset.hero)}　Act ${f.act}　${f.floor}階</b>　${f.gold} G　${pileButton("deck",count(inv.deck))}　<span>${i+1} / ${frames.length} 手</span>`;
    const expanded=el("equipment").querySelector(".deckPower")?.open;
    equipment(inv);
    const report=powerDetails(data.hero??root.dataset.hero,inv,f.floor===56?frames.slice(starts.get(56),i+1):[]);
    report.open=!!expanded;
    el("equipment").prepend(report);
    el("loadout").querySelector("summary").textContent=`デッキパワー・${count(inv.deck)}枚・レリック ${inv.relics.length}個`;
    highlight(i);
  }
  async function show(i,play){
    el("inlineHint")?.remove();
    cancel();
    const id=++version;
    clearTimeout(timer);
    position=i;
    playing=play;
    scores=null;
    if(i===frames.length){
      playing=false;
      busy=false;
      controls();
      renderHistory(i);
      journey.update(i);
      highlight(i);
      el("arena").innerHTML=`<div class="outcome"><strong>${data.win?"心臓撃破":data.hp>0?"ラン終了":"敗北"}</strong><b>${finalFloor(data)}階　残りHP ${data.hp}</b></div>`;
      el("nextMove").textContent="ラン終了";
      el("hand").innerHTML='<div class="finish"><button id="repeatRun">最初から再生</button><button id="reviewRun">ラン全体を振り返る</button></div>';
      el("repeatRun").onclick=restart;
      el("reviewRun").onclick=()=>el("allRewards").scrollIntoView();
      return;
    }
    busy=true;
    controls();
    const f=frames[i];
    try {
      const start=performance.now();
      const {values,best}=await decide(ort,session,fork.bank(i),f,tie);
      if(id!==version)return;
      scores={values,best};
      const move=selected(f);
      if(!move||(!f.manual&&f.moves[best].id!==f.chosen))throw Error("No matching run transition at "+i);
      el("timing").textContent=Math.round(performance.now()-start)+" ms";
      ranking(f,move,values,best,name);
      stats(f,i);
      renderHistory(i);
      const reason=f.manual?"あなたの介入":recommendation(f)||"AIの選択";
      el("nextMove").innerHTML=`<span>${reason}</span><strong>${name(move,f)}</strong>`;
      if(f.enemies){
        const prev=frames[i-1];
        const last=prev?.enemies?{label:name(selected(prev),prev),edge:prev.effect}:null;
        board(f,move,last,last?prev:null,i-starts.get(f.floor)+1);
      }else renderChoice(i,f,move);
      if(f.enemies||f.offer)live.bind(f,direct);
      busy=false;
      schedule();
    }catch(e){if(id===version)fail(e)}
  }
  async function advance(auto){
    if(busy)return;
    if(rewardsOnly())return show(neighbor(1),auto);
    const f=frames[position],id=version;
    busy=true;
    if(!auto)playing=false;
    controls();
    if(f.enemies){
      el("status").textContent="行動中";
      try {await animate(f,frames[position+1])}catch(e){console.warn(e)}
    }
    if(id===version)show(position+1,playing);
  }
  function restart(){show(rewardsOnly()?offers[0]:0,true)}
  function jump(i){
    if(!frames[i].offer)el("onlyOffers").checked=false;
    show(i,false);
  }
  function install(run,bytes,at){
      data=run;
      root.dataset.hero=el("runHero").value=data.hero??"ironclad";
      if(data.previous)el("seedNote").textContent=`${versionStatus(data.hero,data.version)} ${data.version} の比較ランを再生中。介入後もこの版を使います。新たに実行すると標準のモデルに切り替わります。`;
      frames=data.frames;
      if(bytes)fork.reset(run,bytes instanceof Float32Array?bytes:new Float32Array(bytes));
      el("seedCode").value=formatSeed(data.seed);
      el("floorJump").replaceChildren();
      el("onlyOffers").checked=false;
      numberEnemies(frames);
      starts=new Map();
      offers=[];
      frames.forEach((f,i)=>{
        if(f.offer)offers.push(i);
        if(starts.has(f.floor))return;
        starts.set(f.floor,i);
        el("floorJump").add(new Option(f.floor?f.floor+"階　"+title(f):"ネオー",i));
      });
      el("floorJump").disabled=el("scrub").disabled=false;
      setSeedDisabled(false);
      el("onlyOffers").disabled=!offers.length;
      el("scrub").max=frames.length-1;
      journey=routeView(data,title,rooms,jump,visit);
      highlight=mountJournal(el("allRewards"),data,{jp,potions,title,name,where:journey.where,rooms,changes});
      el("showLog").disabled=false;
      if(at==null)restart();else show(at,false);
  }
  async function load(){
    const id=++version;
    const preview=takePreview();
    if(preview){install(...preview);return}
    clearTimeout(timer);
    playing=false;
    busy=true;
    controls();
    root.inert=true;
    try{
      if(!original){
        el("seedNote").textContent="初期ランとアイアンクラッドのモデルを読み込み中…";
        const [run,bytes]=await Promise.all([fetchFile("run.json?v=6"),fetchFile("run.bin",false),helpers.loadIron()]);
        original=[run,bytes];
      }
      if(id!==version)return;
      el("seedNote").textContent="";
      install(...original);
    }catch(e){
      if(id!==version)return;
      if(!frames){fail(e);return}
      el("seedNote").textContent="初期ランの読み込みに失敗しました。もう一度お試しください。";
      show(position,false);
    }finally{root.inert=false}
  }
  for(const id of ["showTrail","showHP"])el(id).addEventListener("click",()=>{playing=false;schedule()});
  el("showLog").onclick=()=>{
    playing=false;
    schedule();
    el("allRewards").scrollIntoView();
  };
  el("copySeed").onclick=async()=>{
    try{await navigator.clipboard.writeText(el("seedCode").value);el("seedNote").textContent="コピーしました。"}
    catch{el("seedCode").select()}
  };
  el("defaultSeed").onclick=load;
  function setSeedDisabled(disabled){
    for(const id of ["runHero","liveSeed","seedCode","analyzeSeed","randomSeed","defaultSeed"])el(id).disabled=disabled;
  }
  el("randomSeed").onclick=()=>{
    const [seed]=crypto.getRandomValues(new BigUint64Array(1));
    el("seedCode").value=formatSeed(seed);
    el("seedForm").requestSubmit();
  };
  el("stopSeed").onclick=()=>controller?.abort();
  el("seedCode").oninput=()=>{el("seedNote").textContent="英数字のシードでA20Hを1ラン計算します。初回は追加データを読み込みます。"};
  el("seedForm").onsubmit=async e=>{
    e.preventDefault();
    const note=el("seedNote");
    let seed;
    try{seed=parseSeed(el("seedCode").value)}catch(error){note.textContent=error.message;return}
    const hero=el("runHero").value,manual=e.submitter===el("liveSeed");
    if(controller)return;
    playing=false;schedule();
    const task=controller=new AbortController();
    const lock=on=>{
      for(const node of root.children)if(node.id!=="seedForm")node.inert=on;
      setSeedDisabled(on);
      el("stopSeed").hidden=!on;
      el("progressRun").hidden=!on;
    };
    if(manual){
      el("inlineHint")?.remove();
      live.begin(task,hero);
      root.dataset.hero=hero;
    }else lock(true);
    el("progressBar").removeAttribute("value");
    el("progressText").textContent="計算が終わると新しいランに切り替わります。";
    note.textContent="シミュレーターを準備中… 初回は追加のダウンロードがあります。";
    try{
      let latest="";
      const opts=manual?{...helpers,onDecision:live.choose}:helpers;
      const result=await simulate(seed,opts,(f,n)=>{
        if(manual)return;
        if(f.offer)latest=f.floor+"階 "+(f.taken>=0?jp(f.offer[f.taken])+"を取得":"全スキップ");
        el("progressBar").value=f.floor;
        el("progressText").textContent=title(f)+(latest?"　直近のカード報酬　"+latest:"");
        note.textContent=`${f.search?.trials?"戦闘を先読み中":"新しいランを計算中"}　Act ${f.act}・${f.floor}階　HP ${f.hp}/${f.max}　${n}手目`;
      },task.signal,null,hero);
      if(controller!==task)return;
      if(manual){
        live.finish();
        result[0].manual=true;
        note.textContent="手動ラン終了。戦績の集計対象外です。";
        install(...result,result[0].frames.length);
      }else{
        const added=recordRun(result[0]);
        note.textContent=added?"戦績に追加しました。ネオーから再生します。":"集計済みのランを再生します。";
        install(...result);
      }
    }catch(err){
      if(controller!==task)return;
      if(manual){live.finish();install(data,null,position)}
      if(!task.signal.aborted)console.error(err);
      note.textContent=task.signal.aborted?"計算を中止しました。":"計算できませんでした。通信環境とブラウザの空きメモリを確認してください。";
      el("seedCode").value=formatSeed(data.seed);
      el("runHero").value=data.hero??"ironclad";
    }finally{if(controller===task){controller=null;lock(false)}}
  };
  el("floorJump").onchange=e=>jump(+e.target.value);
  el("scrub").oninput=e=>jump(+e.target.value);
  el("rewardNext").onclick=()=>jump(neighbor(1));
  el("rewardPrev").onclick=()=>jump(neighbor(-1));
  el("onlyOffers").onchange=()=>{
    if(rewardsOnly())show(offers.find(i=>i>=position)??offers[0],playing);
    else schedule();
  };
  el("speed").onchange=schedule;
  el("restart").onclick=restart;
  el("playback").onclick=()=>{
    if(position===frames.length||(rewardsOnly()&&neighbor(1)==null))return restart();
    playing=!playing;
    schedule();
  };
  el("step").onclick=()=>advance(false);
  el("prev").onclick=()=>show(rewardsOnly()?neighbor(-1):position-1,false);
  for(const id of ["history","allRewards"])el(id).onclick=e=>{
    const button=e.target.closest("[data-step]");
    if(button){
      jump(+button.dataset.step);
      if(id==="allRewards")root.scrollIntoView();
    }
  };
  load();
  return ()=>{root.inert=false;fork.dispose();live.finish();version++;controller?.abort();controller=null;cancel();clearTimeout(timer)};
}
