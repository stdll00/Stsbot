import {powerDetails} from "./power.mjs?v=10";
import {heroes} from "./stats.mjs?v=10";
import {recommendation} from "./combat.mjs?v=10";
import {routeView} from "./route.mjs?v=7";

function clickable(node,label,fn){
  node.tabIndex=0;
  node.setAttribute("role","button");
  node.setAttribute("aria-label",label);
  node.title=label;
  node.onclick=fn;
  node.onkeydown=e=>{
    if(e.key==="Enter"||e.key===" "){e.preventDefault();node.click()}
  };
}

// Bind both a replay decision and a running worker to the same visible cards.
export function mountLive(root,helpers,{name,title,rooms,pause}){
  const {el,jp,enemyName,board,ranking,equipment,numberEnemies,cardView,pileButton}=helpers;
  const bar=document.createElement("div");
  bar.id="liveBar";
  bar.hidden=true;
  bar.innerHTML=`<b id="liveStatus" role="status"></b><button id="delegate">AIに任せる</button>
    <button id="fastFinish">最後まで計算</button><button id="undoLive">中止して戻る</button>`;
  root.querySelector(".demo-grid").before(bar);
  let pending,mode,timer,controller,hero,lastFloor,queuedCard,lastPaint;
  const next=el("nextMove"),arena=el("arena"),hand=el("hand"),rank=el("ranking");
  const initialRanking=rank.onclick;
  const chosen=f=>f.moves.find(m=>m.id===f.chosen);
  function busy(on){
    arena.inert=hand.inert=rank.inert=next.inert=on;
  }
  function bind(f,select){
    const end=f.moves.find(m=>m.verb==="END_TURN");
    const skip=f.moves.find(m=>m.verb==="SKIP"||f.offer&&m.verb==="CONFIRM");
    const extra=end??skip;
    if(extra)next.insertAdjacentHTML("beforeend",`<button id="directAction">${end?"ターン終了":"スキップ"}</button>`);
    if(extra)el("directAction").onclick=()=>select(extra.id);
    if(!f.enemies){
      if(f.offer){
        [...arena.querySelectorAll(".offer-run>div")].forEach((node,j)=>{
          const card=f.moves.find(m=>m.verb==="SELECT_CARD"&&m.source===10+j);
          const open=f.moves.find(m=>m.kind==="CARD");
          if(card||open)clickable(node,jp(f.offer[j])+"を取得",()=>select((card??open).id,card?null:{slot:j,name:f.offer[j]}));
        });
      }
      return;
    }
    const foes=[...arena.querySelectorAll(".opponent")];
    const cards=[...hand.querySelectorAll(".cards .illustration")];
    const fromList=hand.querySelector(".cards.selection");
    function clear(){
      for(const node of foes){
        node.removeAttribute("role");
        node.removeAttribute("tabindex");
        node.removeAttribute("aria-label");
        node.removeAttribute("title");
        node.onclick=node.onkeydown=null;
      }
      cards.forEach(node=>node.classList.remove("aiming"));
      el("aim")?.remove();
    }
    const entries=fromList?f.moves.filter(m=>m.verb==="SELECT_CARD"):f.hand;
    cards.forEach((node,i)=>{
      const c=entries[i];
      const moves=fromList?[c]:f.moves.filter(m=>m.verb==="PLAY"&&m.source===c.slot);
      if(!moves.length)return;
      clickable(node,jp(c.name)+(moves.length>1?"の対象を選ぶ":fromList?"を選ぶ":"を使う"),()=>{
        clear();
        if(moves.length===1)return select(moves[0].id);
        pause();
        clearTimeout(timer);
        if(controller)setMode("manual");
        node.classList.add("aiming");
        next.insertAdjacentHTML("afterbegin",`<div id="aim">${jp(c.name)} → 対象の敵を選択　<button>取消</button></div>`);
        el("aim").querySelector("button").onclick=clear;
        f.enemies.forEach((enemy,j)=>{
          const move=moves.find(m=>m.target===enemy.slot);
          if(move)clickable(foes[j],enemyName(enemy)+"を対象にする",()=>select(move.id));
        });
      });
    });
  }
  function setMode(value){
    mode=value;
    el("delegate").textContent=mode==="manual"?"AIに任せる":"次の手で止める";
    el("fastFinish").hidden=mode==="fast";
  }
  function finish(){
    clearTimeout(timer);
    pending?.();
    pending=controller=null;
    root.classList.remove("inLive");
    bar.hidden=true;
    busy(false);
    rank.onclick=initialRanking;
    el("mapRail").inert=false;
  }
  function begin(task,character,first,card){
    controller=task;
    hero=character;
    queuedCard=card;
    lastFloor=null;
    lastPaint=0;
    pause();
    root.classList.add("inLive");
    bar.hidden=false;
    busy(true);
    el("mapRail").inert=true;
    el("liveStatus").textContent=heroes[hero]+"　シミュレーターを準備中…";
    el("status").textContent="ライブ介入";
    next.textContent=first?"あなたの選択　"+first:"ネオーから開始します";
    setMode("manual");
    el("undoLive").onclick=()=>{task.abort();pending?.()};
    el("delegate").onclick=()=>{
      if(mode==="manual"){setMode("auto");pending?.()}
      else{setMode("manual");clearTimeout(timer)}
    };
    el("fastFinish").onclick=()=>{setMode("fast");pending?.()};
  }
  function draw(f,values,best,i,partial){
    const {frames,inventory,maps}=partial;
    const prev=frames.at(-1),move=f.moves[best];
    const inv=f.deck?f:inventory.at(-1);
    const count=Object.values(inv.deck).reduce((a,b)=>a+b,0);
    numberEnemies([f]);
    const expanded=el("equipment").querySelector(".deckPower")?.open;
    equipment(inv);
    const report=powerDetails(hero,inv,f.floor===56?[...frames.filter(x=>x.floor===56),f]:[]);
    report.open=!!expanded;
    el("equipment").prepend(report);
    el("loadout").querySelector("summary").textContent=`デッキパワー・${count}枚・レリック ${inv.relics.length}個`;
    const label=`Act ${f.act}　${f.floor}階　HP ${f.hp}/${f.max}　${f.gold} G`;
    el("liveStatus").textContent=label;
    el("timing").textContent="ライブ";
    ranking(f,null,values,best,name);
    next.innerHTML=`<span>★ ${recommendation(f)||"AI推奨"}</span><strong>${name(move,f)}</strong>`;
    arena.onclick=arena.onkeydown=null;
    if(f.enemies){
      const last=prev?.enemies?{label:name(chosen(prev),prev),edge:prev.effect}:null;
      board(f,{},last,last?prev:null,i-frames.findLastIndex(x=>x.floor!==f.floor));
    }else{
      const offers=f.kind==="CARD_REWARD"&&f.cards.length?f.cards:null;
      const options=offers?offers.map((id,j)=>f.moves.find(m=>m.verb==="SELECT_CARD"&&m.source===10+j)):f.moves;
      arena.innerHTML=`<div class="scene"><small>${mode==="manual"?"あなたの選択":"AIが進行中"}</small><h2>${title(f)}</h2>
        <div class="choices-run ${offers?"offer-run":""}">${options.map((m,j)=>`<div><span>${m===move?"★ 推奨":"候補"}</span>${offers?cardView({name:offers[j]}):"<b>"+name(m,f)+"</b>"}</div>`).join("")}</div></div>`;
      [...arena.querySelectorAll(".choices-run>div")].forEach((node,j)=>{
        const m=options[j];
        if(m)clickable(node,name(m,f),()=>pending?.(m.id));
      });
      hand.innerHTML=`<div class="hand-head"><b>${heroes[hero]}</b>${pileButton("deck",count)}</div>
        <div class="consequence">${prev?"直前　"+name(chosen(prev),prev):"ラン開始"}</div>`;
    }
    el("history").innerHTML=frames.slice(-15).reverse().map(x=>`<div><span>${x.floor}階</span><b>${x.manual?"あなた":"AI"}</b><small>${name(chosen(x),x)}</small></div>`).join("");
    if(lastFloor!==f.floor){
      lastFloor=f.floor;
      const stage={...partial,frames:[...frames,{...f,chosen:-1,moves:[{id:-1}]}]};
      const graph=routeView(stage,title,rooms).graph(f.act,i);
      el("mapRail").innerHTML=`<div class="railTitle"><b>Act ${f.act}　通過ルート</b></div>${graph||"<p>ルート選択後に表示します</p>"}`;
    }
  }
  function choose(f,values,best,i,partial){
    if(queuedCard){
      const m=f.moves.find(m=>m.verb==="SELECT_CARD"&&m.source===10+queuedCard.slot&&m.name===queuedCard.name);
      queuedCard=null;
      if(f.kind==="CARD_REWARD"&&m)return m.id;
    }
    if(mode==="fast"){
      if(performance.now()-lastPaint>120){
        el("liveStatus").textContent=`計算中　${f.floor}階　HP ${f.hp}/${f.max}　${i+1}手目`;
        lastPaint=performance.now();
      }
      return;
    }
    if(f.moves.length===1&&f.moves[0].verb==="CONFIRM")return;
    draw(f,values,best,i,partial);
    busy(false);
    rank.onclick=e=>{
      const b=e.target.closest("[data-action]");
      if(b)pending?.(+b.dataset.action);
    };
    bind(f,id=>pending?.(id));
    return new Promise(resolve=>{
      pending=id=>{
        clearTimeout(timer);
        pending=null;
        busy(true);
        if(id!=null)setMode("manual");
        const m=id==null?f.moves[best]:f.moves.find(x=>x.id===id);
        next.textContent=(id==null?"AI":"あなた")+"　"+name(m,f);
        resolve(id);
      };
      if(mode==="auto")timer=setTimeout(()=>pending?.(),(f.enemies?1050:1750)/Number(el("speed").value));
    });
  }
  return {bind,begin,choose,finish};
}
