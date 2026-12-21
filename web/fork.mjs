import {simulate} from "./seed.mjs?v=10";
import {outcome} from "./journal.mjs?v=7";

const selected=f=>f.moves.find(m=>m.id===f.chosen);
const result=run=>(run.win?"心臓撃破":run.hp<=0?"敗北":"終了")+" · "+(run.endFloor??run.frames.at(-1).floor)+"階 · HP "+run.hp;
const place=f=>`Act ${f.act} ・ ${f.floor}階${f.turn?" ・ T"+f.turn:""}`;

// A fork owns only the encoder vectors generated after its split point.
// Shared frames still refer to the bank of the run that produced them.
export function bankFor(entry,i){
  while(entry.parent&&i<entry.index)entry=entry.parent;
  return entry.bank;
}

export function mountFork(helpers,view){
  const {el,jp,potions,changes,numberEnemies}=helpers;
  const {name,title,install,pause,jump}=view;
  const dialog=el("forkDialog"),panel=el("variations");
  let entries=[],current,active,task,waiting,stepMode=false;
  function actionName(m,f){
    const item=name(m,f);
    if(m.verb==="USE_POTION"&&f.enemies)return item+"を使用";
    if(m.verb==="DISCARD_POTION"&&f.enemies)return item+"を捨てる";
    if(m.verb==="PLAY")return item+"　手札 "+(m.source+1);
    if(m.verb==="CONFIRM"&&f.kind==="COMBAT_REWARD")return "残りの報酬を見送る";
    return item;
  }
  function situation(f){
    const foes=f.enemies?.map(e=>helpers.enemyName(e)+" HP "+e.hp+(e.damage?"（攻撃 "+e.damage+(e.hits>1?"×"+e.hits:"")+"）":"")).join("、");
    return `<div class="forkSituation"><b>${place(f)}　${foes||title(f)}</b>
      <span>HP ${f.hp} / ${f.max}　${f.enemies?"ブロック "+f.block+"　エナジー "+f.energy:f.gold+" G"}</span>
      ${f.hand?.length?`<small>手札　${f.hand.map(c=>jp(c.name)+" ("+(c.cost===-1?"X":c.cost<0?"−":c.cost)+")").join("、")}</small>`:""}</div>`;
  }
  function choices(f,values,best,except){
    return f.moves.map((m,i)=>({m,i})).sort((a,b)=>values[b.i]-values[a.i]).map(({m,i})=>
      `<button type="button" data-action="${m.id}" ${m.id===except?"disabled":""}>
        <span>${i===best?"★ ":""}${actionName(m,f)}</span>
        <small>${m.id===except?"現在の手":values[i].toFixed(2)}</small></button>`).join("");
  }
  function immediate(run,i){
    const f=run.frames[i],n=run.frames[i+1];
    if(!n&&run.hp==null)return "";
    const info=f.enemies?changes(f.effect):outcome(run,i,jp,potions);
    return [info,n?(n.floor!==f.floor||n.kind!==f.kind?title(n):""):"ラン終了","HP "+(n??run).hp].filter(Boolean).join(" ・ ");
  }
  function metrics(entry,i){
    const run=entry.run,f=run.frames[i];
    const next=run.frames.slice(i+1).find(x=>x.floor!==f.floor);
    const hand=actionName(selected(f),f);
    return `<div><b>${entry.label}</b><strong>${hand}</strong><small>直後　${immediate(run,i)}</small>
      <small>${next?next.floor+"階到着　HP "+next.hp+" / "+next.max+" ・ "+next.gold+" G":"この階で終了"}</small>
      <span>${result(run)}</span></div>`;
  }
  function checkpoints(entry,index){
    const points=new Map();
    for(let i=index;i<entry.run.frames.length;i++){
      const f=entry.run.frames[i];
      if(!points.has(f.floor))points.set(f.floor,{i,text:title(f)+"　HP "+f.hp+"　"+f.gold+" G"});
    }
    return points;
  }
  function compareFloors(parent,branch,index){
    const pair=[parent,branch],points=pair.map(x=>checkpoints(x,index));
    const floors=[...new Set(points.flatMap(p=>[...p.keys()]))].sort((a,b)=>a-b);
    if(floors.length<2)return "";
    return `<details class="compareFloors"><summary>介入後のルート・到着時のHPを比較</summary>
      <div><b>階</b>${pair.map(x=>`<b>${x.label}</b>`).join("")}
      ${floors.slice(1).map(floor=>`<b>${floor}</b>`+points.map((p,j)=>{
        const point=p.get(floor);
        return point?`<button data-side="${j}" data-mark="${point.i}">${point.text}</button>`:"<span>—</span>";
      }).join("")).join("")}</div></details>`;
  }
  function summary(){
    panel.hidden=!active;
    if(!active)return;
    const {parent,index}=active;
    panel.innerHTML=`<div class="forkSummary"><label>表示中
        <select id="runVersion">${entries.map((entry,i)=>`<option value="${i}" ${entry===current?"selected":""}>${entry.label}${i?"　"+entry.run.frames[entry.index].floor+"階":""}</option>`).join("")}</select></label>
        <button id="goFork">介入地点へ</button><button id="compareFork">結果を比較</button>
        <small>${result(current.run)}</small></div>
      <div id="forkComparison" hidden>
        <b>${place(active.run.frames[index])} ・ ${index+1}手目から分岐</b>
        <div class="forkPair">${metrics(parent,index)}${metrics(active,index)}</div>
        ${compareFloors(parent,active,index)}
        <div class="forkMarks">${active.run.frames.slice(index).map((f,j)=>f.manual?`<button data-mark="${index+j}">${f.floor}階　${actionName(selected(f),f)}</button>`:"").join("")}</div>
        <small>同じシードでの各1ランの結果です。別シードの実行、タブの切り替え、再読み込みで介入履歴は消えます。</small>
      </div>`;
    el("runVersion").onchange=e=>{
      current=entries[+e.target.value];
      if(current.parent&&current!==active.parent)active=current;
      const target=current===active||current===active.parent?active.index:current.index;
      install(current.run,target);
      summary();
    };
    el("goFork").onclick=()=>jump(current===active||current===active.parent?active.index:current.index);
    el("compareFork").onclick=()=>{el("forkComparison").hidden=!el("forkComparison").hidden};
    el("forkComparison").onclick=e=>{
      const b=e.target.closest("[data-mark]");
      if(!b)return;
      current=b.dataset.side==="0"?parent:active;
      install(current.run,+b.dataset.mark);
      summary();
    };
  }
  function reset(run,bank){
    current={label:run.manual?"元の手動ラン":"元のAIラン",run,bank,index:0};
    entries=[current];
    active=null;
    panel.hidden=true;
    panel.replaceChildren();
  }
  function close(){
    task?.abort();
    waiting?.();
    waiting=null;
    task=null;
    dialog.close();
  }
  function open(index,values,best,action){
    const f=current.run.frames[index];
    if(task||!f||f.moves.length<2)return;
    pause();
    stepMode=false;
    dialog.innerHTML=`<div class="forkTitle"><h2>この手に介入</h2><button id="cancelFork">閉じる</button></div>
      <section id="forkBody">${situation(f)}
      <p>別の手を選ぶと、同じシードでここから計算します。★ はAIの推奨です。</p>
      <label class="forkCheck"><input id="stepMode" type="checkbox">次の手も自分で選ぶ</label>
      <div class="forkChoices">${choices(f,values,best,f.chosen)}</div>
      <button id="startFork" disabled>手を選んでください</button></section>`;
    el("cancelFork").onclick=close;
    dialog.oncancel=e=>{e.preventDefault();close()};
    const list=dialog.querySelector(".forkChoices");
    const select=b=>{
      list.querySelector(".chosenMove")?.classList.remove("chosenMove");
      b.classList.add("chosenMove");
      if(f.moves.find(m=>m.id===+b.dataset.action)?.kind==="CARD")el("stepMode").checked=true;
      const start=el("startFork");
      start.disabled=false;
      start.textContent="この手でシミュレーション";
      start.onclick=()=>{
        stepMode=el("stepMode").checked;
        calculate(index,+b.dataset.action);
      };
    };
    list.onclick=e=>{
      const b=e.target.closest("button:enabled");
      if(b)select(b);
    };
    dialog.showModal();
    const initial=list.querySelector(`[data-action="${action}"]:enabled`);
    if(initial){select(initial);initial.scrollIntoView({block:"nearest"})}
  }
  async function direct(index,action,live,card){
    if(task)return;
    const parent=current,run=parent.run,f=run.frames[index];
    const controller=task=new AbortController();
    const move=f.moves.find(m=>m.id===action);
    live.begin(controller,run.hero??"ironclad",card?jp(card.name):actionName(move,f),card);
    try{
      const [branch,bank]=await simulate(run.seed,helpers,()=>{},controller.signal,{run,index,action,choose:live.choose});
      if(task!==controller)return;
      live.finish();
      current=active={run:branch,bank,index,parent,label:"介入 "+entries.length};
      entries.push(current);
      install(branch,index);
      summary();
      el("forkComparison").hidden=false;
      panel.scrollIntoView({block:"nearest"});
    }catch(err){
      if(task!==controller)return;
      live.finish();
      install(run,index);
      if(!controller.signal.aborted){
        console.error(err);
        el("seedNote").textContent="再計算に失敗したため、介入前に戻りました。";
      }
    }finally{if(task===controller)task=null}
  }
  async function calculate(index,action){
    const parent=current,run=parent.run,first=run.frames[index];
    const controller=task=new AbortController();
    const body=el("forkBody");
    el("cancelFork").textContent="中止";
    body.innerHTML=`<div class="forkIntro">${place(first)}　${actionName(selected(first),first)} → <b>${actionName(first.moves.find(m=>m.id===action),first)}</b></div>
      <p id="forkImmediate"></p><p id="forkStatus" role="status">シミュレーターを準備中… 初回は追加データを読み込みます。</p>
      <progress id="forkProgress" max="56"></progress>
      <div id="liveChoice"></div><div id="liveFloors"></div>
      <button id="takeOver">${stepMode?"次の手で停止します":"次の手に介入"}</button>`;
    const takeover=el("takeOver"),live=el("liveChoice"),status=el("forkStatus"),recent=el("liveFloors");
    takeover.onclick=()=>{
      stepMode=!stepMode;
      takeover.textContent=stepMode?"次の手で停止します":"次の手に介入";
    };
    function choose(f,values,best){
      if(!stepMode)return;
      numberEnemies([f]);
      status.textContent="次の手を選んでください。★ はAIの推奨です。";
      takeover.hidden=true;
      recent.hidden=true;
      live.innerHTML=situation(f)+`<div class="forkChoices">${choices(f,values,best)}</div>
        <button id="autoFinish">ここからAIに任せる</button>`;
      return new Promise(resolve=>{
        waiting=resolve;
        live.onclick=e=>{
          const b=e.target.closest("button");
          if(!b)return;
          waiting=null;
          stepMode=b.id!=="autoFinish";
          live.replaceChildren();
          takeover.hidden=false;
          recent.hidden=false;
          takeover.textContent=stepMode?"次の手で停止します":"次の手に介入";
          resolve(stepMode?+b.dataset.action:null);
        };
      });
    }
    try{
      const [branch,bank]=await simulate(run.seed,helpers,(f,n,partial)=>{
        if(n===index+2)el("forkImmediate").textContent="介入直後　"+immediate(partial,index);
        if(n>index+1&&f.floor!==partial.frames[n-2].floor){
          const row=document.createElement("div");
          row.textContent=f.floor+"階　"+title(f)+"　HP "+f.hp+"　"+f.gold+" G";
          recent.prepend(row);
          if(recent.childElementCount>4)recent.lastChild.remove();
        }
        el("forkProgress").value=f.floor;
        status.textContent=place(f)+"　HP "+f.hp+" / "+f.max+"　"+(n-index)+"手目　"+actionName(selected(f),f);
      },controller.signal,{run,index,action,choose});
      if(task!==controller)return;
      task=null;
      current=active={run:branch,bank,index,parent,label:"介入 "+entries.length};
      entries.push(current);
      dialog.close();
      install(branch,index);
      summary();
      el("forkComparison").hidden=false;
      panel.scrollIntoView({block:"nearest"});
    }catch(err){
      if(task!==controller)return;
      task=null;
      console.error(err);
      el("cancelFork").textContent="閉じる";
      body.textContent="再計算できませんでした。元のランはそのままです。通信環境を確認してもう一度お試しください。";
    }
  }
  return {open,direct,reset,bank:i=>bankFor(current,i),dispose:close};
}
