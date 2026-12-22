import {simulate,formatSeed,finalFloor} from "./seed.mjs?v=10";
import {decide} from "./combat.mjs?v=10";
import {modelVersion,describeModel,isVersion,releaseNote,showWins} from "./versions.mjs?v=10";
import {mountComparison} from "./compare.mjs?v=10";

export const heroes={ironclad:"アイアンクラッド",silent:"サイレント",defect:"ディフェクト",watcher:"ウォッチャー"};
export const heroOptions=Object.entries(heroes).map(([key,name])=>`<option value="${key}">${name}</option>`).join("");
const prefix="stsbot.a20h.v1.";
// Original browser runs had no version field; these four checkpoints became v1.0.
const initialVersion="v1.0";
const temporary=new Map();
let latest,preview;
export function takePreview(){
  const result=preview;
  preview=null;
  return result;
}

export function recordRun(run){
  if(run.manual||run.previous||run.frames.some(f=>f.manual))return false;
  const {hero,seed,win}=run,version=run.version??modelVersion(hero);
  const original=prefix+hero+"."+seed;
  const key=original+"."+(version||"unknown");
  const row={hero,seed,win,version,floor:finalFloor(run),at:Date.now()};
  if(temporary.has(key))return false;
  try{
    if(localStorage.getItem(key)||(version===initialVersion&&localStorage.getItem(original)))return false;
    localStorage.setItem(key,JSON.stringify(row));
  }catch{
    temporary.set(key,row);
  }
  return true;
}
function records(){
  const rows=new Map(temporary);
  try{
    for(const key of Object.keys(localStorage)){
      if(!key.startsWith(prefix))continue;
      try{
        const row=JSON.parse(localStorage.getItem(key));
        if(!Object.hasOwn(heroes,row.hero)||!/^\d{1,20}$/.test(row.seed)||!Number.isInteger(row.floor))continue;
        if(!Object.hasOwn(row,"version"))row.version=initialVersion;
        if(!isVersion(row.version))row.version="";
        if(row.win&&row.floor===56)row.floor=57;
        rows.set(key,row);
      }catch{}
    }
  }catch{}
  return [...rows.values()].sort((a,b)=>b.at-a.at);
}
const wins=rows=>rows.filter(r=>r.win).length;
const rate=rows=>rows.length?(100*wins(rows)/rows.length).toFixed(1)+"%":"—";
const el=id=>document.getElementById(id);

export function mountHome(root,loadIron,combatLabel){
  let task;
  root.innerHTML=`<div class="league">
    <section class="scoreBoard">
      <div class="totals" id="overall"></div>
      <div class="runner">
        <h2>AIに挑戦させる <span id="selectedModel"></span></h2>
        <div class="batch">
          <select aria-label="キャラクター" id="hero">${heroOptions}<option value="all">4キャラ順番に</option></select>
          <select aria-label="ラン数" id="attempts"><option value="1">1ラン</option><option value="5">5ラン</option><option value="10">10ラン</option><option value="0">連続</option></select>
          <button id="battleStart">▶ 実行</button><button id="battleStop" hidden>中止</button>
        </div>
        <p id="running" role="status">ランダムシードでネオーから心臓撃破を目指します。</p>
        <progress id="battleProgress" hidden max="56"></progress>
        <button id="watchLast" hidden>直近のランを観る・介入する →</button>
      </div>
    </section>
    <section><h2>キャラ別の成績</h2><div id="standings"></div></section>
    <button hidden id="releaseNote" aria-haspopup="dialog" aria-controls="versions">
      <span class="releaseMore">更新履歴 <svg aria-hidden="true"><use href="./icons.svg#arrow"/></svg></span>
    </button>
    <section id="wins" class="panel" hidden></section>
    <section id="modelMatch" class="panel" hidden></section>
    <section class="panel recentRuns"><h2>最近の結果</h2><div id="lastRuns"></div></section>
    <p id="storageNote"></p>
    <p>勝利条件はA20での心臓撃破です。キャラ・モデルのバージョン・シードの組み合わせごとに1回集計します。バージョン表示を始める前の記録は同じモデルの v1.0 に含めます。初期デモの再生・手動介入・中止は対象外です。別の画面に移動すると実行中の計算を中止します。</p>
    <p>アイアンクラッドは鍵の取り逃しと即敗北を確認します。他の3キャラは第2幕ボス戦で各キャラ専用のモデルを使い、サイレントは第3〜4幕でも先読みします。モデルによって学習量や強さが異なります。</p>
  </div>`;
  releaseNote(el("releaseNote"),heroes);
  showWins(el("wins"),heroes);
  const disposeComparison=mountComparison(el("modelMatch"),heroes,result=>{
    preview=result;
    location.hash="demo";
  },on=>{
    el("wins").inert=on;
    root.querySelector(".scoreBoard").inert=on;
    el("standings").inert=on;
    el("status").textContent=on?"端末内で比較中":"このブラウザの記録";
  },loadIron,combatLabel);
  el("scope").hidden=!modelVersion("ironclad");
  el("recordScope").onchange=refresh;
  function refresh(){
    const active=!el("scope").hidden&&el("recordScope").value==="current";
    const rows=records().filter(r=>!active||r.version===modelVersion(r.hero));
    describeModel(el("selectedModel"),el("hero").value);
    el("overall").innerHTML=`<b>A20H　総合勝率</b><strong>${rate(rows)}</strong><div>${rows.length} ラン　${wins(rows)} 勝　${rows.length-wins(rows)} 敗</div>`;
    el("standings").innerHTML=Object.entries(heroes).map(([key,label])=>{
      const subset=rows.filter(r=>r.hero===key);
      const best=subset.length?subset.reduce((n,r)=>Math.max(n,r.floor),0)+"階":"—";
      const mean=subset.length?(subset.reduce((n,r)=>n+r.floor,0)/subset.length).toFixed(1)+"階":"—";
      const current=modelVersion(key);
      const version=subset.some(r=>r.version!==current)?"全バージョン":current;
      return `<button data-hero="${key}" aria-pressed="${key===el("hero").value}"><b>${label} <span class="modelTag">${version}</span></b><strong>${rate(subset)}</strong>
        <span>${wins(subset)} 勝 / ${subset.length} ラン</span><small>平均 ${mean}　最高 ${best}</small></button>`;
    }).join("");
    el("lastRuns").innerHTML=rows.slice(0,8).map(r=>`<div><b>${heroes[r.hero]} <span class="modelTag">${r.version||"版不明"}</span></b><span class="${r.win?"won":""}">${r.win?"心臓撃破":"敗北"}</span><span>${r.floor}階</span><code>${formatSeed(r.seed)}</code></div>`).join("")||"<p>まだ記録はありません。最初のランが終わると、ここに結果が残ります。</p>";
    el("storageNote").textContent=temporary.size?"ブラウザに保存できなかった結果は、ページを閉じると消えます。":"成績はこのブラウザに保存されます。";
    el("watchLast").hidden=!latest||!!task;
  }
  function lock(on){
    el("hero").disabled=el("attempts").disabled=el("battleStart").hidden=on;
    el("battleStop").hidden=el("battleProgress").hidden=!on;
    el("standings").inert=on;
    el("wins").inert=on;
    el("modelMatch").inert=on;
    el("status").textContent=on?"端末内で対戦中":"このブラウザの記録";
    refresh();
  }
  el("standings").onclick=e=>{
    const key=e.target.closest("[data-hero]")?.dataset.hero;
    if(key){el("hero").value=key;el("hero").onchange()}
  };
  el("hero").onchange=()=>{
    for(const option of el("attempts").options){
      if(+option.value)option.textContent=(el("hero").value==="all"?"各":"")+option.value+"ラン";
    }
    refresh();
  };
  el("watchLast").onclick=()=>{preview=latest;location.hash="demo"};
  el("battleStop").onclick=()=>task?.abort();
  el("battleStart").onclick=async()=>{
    if(task)return;
    const controller=task=new AbortController();
    const choice=el("hero").value;
    const limit=+el("attempts").value*(choice==="all"?4:1);
    const note=el("running"),bar=el("battleProgress");
    let completed=0,won=0;
    lock(true);
    try{
      while(!limit||completed<limit){
        const hero=choice==="all"?Object.keys(heroes)[completed%4]:choice;
        const seed=String(crypto.getRandomValues(new BigUint64Array(1))[0]);
        const label=`${completed+1}${limit?"/"+limit:""} ラン目　${heroes[hero]}`;
        note.textContent=label+"　モデルを準備中…";
        bar.removeAttribute("value");
        const model=hero==="ironclad"?await loadIron():{};
        if(controller.signal.aborted)throw new DOMException("Cancelled","AbortError");
        const result=await simulate(seed,{...model,decide},(f,n)=>{
          note.textContent=`${label}　Act ${f.act}・${f.floor}階　HP ${f.hp}/${f.max}　${n}手`;
          bar.value=f.floor;
        },controller.signal,null,hero);
        if(controller.signal.aborted)break;
        latest=result;
        recordRun(result[0]);
        completed++;
        won+=Number(result[0].win);
        refresh();
      }
      note.textContent=`今回の結果　${completed} ラン中 ${won} 勝　${completed-won} 敗`;
    }catch(err){
      if(controller.signal.aborted)note.textContent=`中止しました。完走した ${completed} ランを集計しました。`;
      else{console.error(err);note.textContent="計算に失敗しました。通信環境を確認して再試行してください。"}
    }finally{
      if(task===controller){task=null;lock(false)}
    }
  };
  function sync(e){if(!e.key||e.key.startsWith(prefix))refresh()}
  window.addEventListener("storage",sync);
  lock(false);
  return ()=>{disposeComparison();window.removeEventListener("storage",sync);el("scope").hidden=true;el("recordScope").onchange=null;task?.abort();task=null;root.replaceChildren()};
}
