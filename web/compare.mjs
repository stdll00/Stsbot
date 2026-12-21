import {simulate,parseSeed,formatSeed} from "./seed.mjs?v=10";
import {decide} from "./combat.mjs?v=10";
import {modelVersion,exampleSeed} from "./versions.mjs?v=10";

// Only the last pair lives in memory. Comparisons never enter the random-run standings.
let pair;
const el=id=>document.getElementById(id);

export function firstDifference(a,b){
  const count=Math.min(a.length,b.length);
  for(let i=0;i<count;i++)if(a[i].chosen!==b[i].chosen)return i;
  return -1;
}

export function mountComparison(root,heroes,watch,lock){
  const available=Object.keys(heroes).filter(hero=>modelVersion(hero,true));
  if(!available.length)return ()=>{};
  root.hidden=false;
  root.innerHTML=`
    <div class="matchHeader">
      <h2>同じシードで新旧モデルを比較</h2>
      <span id="matchVersions"></span>
    </div>
    <form id="matchForm">
      <select id="matchHero" aria-label="比較するキャラクター"></select>
      <input id="matchSeed" aria-label="比較するシード" maxlength="13" placeholder="空欄ならランダム" autocomplete="off" spellcheck="false">
      <button id="matchExample" type="button">終盤の例を入力</button>
      <button id="matchStart">比較する</button>
      <button id="matchStop" type="button" hidden>中止</button>
    </form>
    <p id="matchStatus" role="status"></p>
    <div id="matchResult" hidden></div>`;
  const hero=el("matchHero"),seed=el("matchSeed"),start=el("matchStart"),stop=el("matchStop");
  const status=el("matchStatus"),result=el("matchResult"),example=el("matchExample");
  for(const h of available)hero.add(new Option(heroes[h],h));
  let controller;
  function ready(){
    el("matchVersions").textContent=modelVersion(hero.value,true)+" → "+modelVersion(hero.value);
    example.hidden=!exampleSeed(hero.value);
    status.textContent="ネオーから2ランを計算します。比較結果は戦績に含めません。";
    result.hidden=true;
  }
  function show(){
    const [old,now]=pair.map(([run])=>run);
    const at=firstDifference(old.frames,now.frames);
    const where=at<0?"最後まで同じ行動":`最初に手が分かれたのは${old.frames[at].floor===0?"ネオー":old.frames[at].floor+"階"}（${at+1}手目）`;
    status.textContent=`${heroes[now.hero]}　${formatSeed(now.seed)}　·　${where}`;
    result.replaceChildren();
    for(const [i,[run,bank]] of pair.entries()){
      const end=run.frames.at(-1);
      const row=document.createElement("div");
      const firstKey=run.frames.findIndex(frame=>frame.keyGuard);
      const boss=run.frames.findIndex(frame=>frame.floor===33&&frame.enemies?.length);
      row.innerHTML=`<div><b>${i?"公開中":"旧版"} ${run.version}</b>
        <strong>${run.win?"心臓撃破":end.floor+"階"}</strong></div>
        <div class="floorTrack"><i style="width:${100*Math.min(56,end.floor)/56}%"></i></div>
        <small>Act ${end.act} ・ ${run.frames.length}手 ・ 鍵${end.keys.length}本</small>
        <div class="matchTools"><button type="button">${at<0?"最初":"分岐点"}から見る →</button></div>`;
      row.querySelector("button").onclick=()=>watch([run,bank,Math.max(at,0)]);
      function shortcut(index,label){
        if(index<0)return;
        const jump=document.createElement("button");
        jump.type="button";
        jump.textContent=label+" →";
        jump.onclick=()=>watch([run,bank,index]);
        row.querySelector(".matchTools").append(jump);
      }
      shortcut(boss,"33階のボス戦");
      if(firstKey>=0)shortcut(firstKey,run.frames[firstKey].floor+"階の鍵判断");
      result.append(row);
    }
    result.hidden=false;
  }
  seed.oninput=ready;
  hero.onchange=ready;
  example.onclick=()=>{
    seed.value=exampleSeed(hero.value);
    ready();
    status.textContent="公開版が終盤まで進んだシードをセットしました。端末によって結果が変わる場合があります。";
  };
  if(pair){
    hero.value=pair[0][0].hero;
    seed.value=formatSeed(pair[0][0].seed);
  }else if(available.includes("silent"))hero.value="silent";
  ready();
  if(pair)show();
  stop.onclick=()=>controller?.abort();
  el("matchForm").onsubmit=async e=>{
    e.preventDefault();
    if(controller)return;
    let code;
    try{
      code=seed.value.trim()?parseSeed(seed.value):String(crypto.getRandomValues(new BigUint64Array(1))[0]);
    }catch(error){status.textContent=error.message;return}
    seed.value=formatSeed(code);
    const task=controller=new AbortController();
    hero.disabled=seed.disabled=example.disabled=start.hidden=result.hidden=true;
    stop.hidden=false;
    lock(true);
    try{
      const next=[];
      // Only keep one Pyodide worker running at a time, including on mobile.
      for(const previous of [true,false]){
        const label=`${previous?1:2}/2　${modelVersion(hero.value,previous)}`;
        status.textContent=label+" を準備中…";
        const output=await simulate(code,{decide,previous},(frame,n)=>{
          status.textContent=`${label}　Act ${frame.act}・${frame.floor}階　HP ${frame.hp}/${frame.max}　${n}手`;
        },task.signal,null,hero.value);
        if(task.signal.aborted)return;
        next.push(output);
      }
      pair=next;
      show();
    }catch(error){
      if(task.signal.aborted)status.textContent="比較を中止しました。";
      else{console.error(error);status.textContent="比較に失敗しました。通信環境を確認して再試行してください。"}
    }finally{
      if(controller===task){
        controller=null;
        hero.disabled=seed.disabled=example.disabled=start.hidden=false;
        stop.hidden=true;
        lock(false);
      }
    }
  };
  return ()=>{controller?.abort();controller=null};
}
