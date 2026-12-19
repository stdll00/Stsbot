import {eventName} from "./events.mjs?v=6";

const pick=f=>f.moves.find(m=>m.id===f.chosen);
const signed=n=>n>0?"+"+n:String(n);
const keys={ruby:"赤い鍵",emerald:"緑の鍵",sapphire:"青い鍵"};
const join=parts=>parts.filter(Boolean).join("　");

function gained(before,after){
  const pool=before.slice();
  return after.filter(x=>{
    const j=pool.indexOf(x);
    if(j<0)return true;
    pool.splice(j,1);
    return false;
  });
}

function deckChanges(a,b,jp){
  const changes=[];
  const delta=new Map([...new Set([...Object.keys(a),...Object.keys(b)])].map(k=>[k,(b[k]||0)-(a[k]||0)]));
  const quantity=n=>n>1?" ×"+n:"";
  for(const [key,n] of delta){
    const upgraded=key+"+",copies=Math.min(-n,delta.get(upgraded)||0);
    if(copies<=0)continue;
    changes.push("強化 "+jp(upgraded)+quantity(copies));
    delta.set(key,n+copies);
    delta.set(upgraded,delta.get(upgraded)-copies);
  }
  for(const [k,n] of delta)if(n)changes.push((n>0?"追加 ":"削除 ")+jp(k)+quantity(Math.abs(n)));
  return changes;
}

// Each transition is attributed to the decision that caused it, including
// automatic rewards on the last combat action and treasure on room entry.
export function outcome(data,i,jp,potions){
  const f=data.frames[i],next=data.frames[i+1];
  const a=data.inventory[f.inventory],b=next?data.inventory[next.inventory]:a;
  const m=pick(f),end=next??data,parts=[];
  if(f.healed)parts.push("回復 +"+f.healed);
  else if(m.name==="RestOption")parts.push(f.hp===f.max?"満タンで回復 0":"回復 0");
  if(end.hp!==f.hp&&!f.enemies&&!f.healed)parts.push("HP "+signed(end.hp-f.hp));
  if(end.max!=null&&end.max!==f.max)parts.push("最大HP "+signed(end.max-f.max));
  if(next&&next.gold!==f.gold)parts.push(signed(next.gold-f.gold)+" G");
  if(a!==b){
    parts.push(...deckChanges(a.deck,b.deck,jp));
    for(const k of gained(a.relics,b.relics))parts.push("レリック入手 "+jp(k));
    for(const k of gained(b.relics,a.relics))parts.push("レリック喪失 "+jp(k));
  }
  if(next){
    for(const k of gained(f.potions,next.potions))parts.push("入手 "+(potions[k]??jp(k)));
    for(const k of gained(next.potions,f.potions)){
      if(k!==m.name)parts.push("消費 "+(potions[k]??jp(k)));
    }
    for(const k of gained(f.keys,next.keys))parts.push(keys[k]+"を入手");
  }
  return join(parts);
}

export function buildJournal(data,{jp,potions,title,name,where,rooms,changes}){
  const {frames}=data,stages=[];
  const actions=frames.map((f,i)=>{
    const m=pick(f),next=frames[i+1];
    // The simulator records a map click on the floor *before* arriving.
    const move=m.kind==="MAP"&&next;
    const dest=move?next:f;
    if(stages.at(-1)?.floor!==dest.floor){
      stages.push({act:dest.act,floor:dest.floor,start:i,arrival:move?i+1:i,rows:[],steps:[],topics:new Set()});
    }
    const stage=stages.at(-1);
    const effect=outcome(data,i,jp,potions);
    let label=name(m,f);
    if(m.verb==="USE_POTION"&&f.enemies)label+="を使用";
    if(m.verb==="DISCARD_POTION"&&f.enemies)label+="を破棄";
    const detail=f.enemies?join([changes(f.effect),effect.replace(/回復 \+\d+　?/,"")]):effect;
    const step={i,label:f.manual?"介入　"+label:label,detail,context:f.enemies?"T"+f.turn:title(f)};
    stage.steps.push(step);
    return {m,label,effect};
  });
  for(const [index,s] of stages.entries()){
    const first=frames[s.arrival],before=frames[s.start],last=s.steps.at(-1).i;
    const end=frames[last+1]??data;
    const route=actions[s.start].m;
    const room=route.kind==="MAP"?route.name:first.room;
    const event=s.steps.map(({i})=>frames[i]).find(f=>f.kind==="EVENT")?.event;
    const place=event?eventName(event):first.enemies?title(first):first.kind==="BOSS_RELIC"?"ボスレリック":
      first.kind==="NEOW"?"ネオー":rooms[room]??title(first);
    const location=route.kind==="MAP"?where(route):rooms[room];
    s.heading=location&&rooms[room]!==place?location+" → "+place:location||place;
    s.hp=before.hp+" → "+end.hp;
    s.gold=before.gold+" → "+(end.gold??frames[last].gold);
    const add=(i,topic,label,detail="")=>{
      s.topics.add(topic);
      s.rows.push({i,topic,label,detail});
    };
    for(let i=s.start;i<=last;i++){
      const f=frames[i],{m,label,effect}=actions[i];
      const others=kind=>f.moves.filter(x=>x!==m&&x.kind===kind).map(x=>name(x,f));
      const passed=arr=>arr.length?"見送り　"+arr.join("、"):"";
      if(m.kind==="MAP"){
        const alt=f.moves.filter(x=>x.kind==="MAP"&&x!==m).map(where);
        add(i,"ルート",alt.length?"選択　"+where(m):"一本道",join([passed(alt),effect]));
      }else if(f.enemies){
        const start=i;
        while(i<last&&!frames[i].effect.combat_won&&!frames[i].effect.escaped&&frames[i+1].enemies)i++;
        const battle=frames.slice(start,i+1),final=frames[i];
        const total=k=>battle.reduce((n,x)=>n+x.effect[k],0);
        const result=final.effect.combat_won?"勝利":final.effect.escaped?"逃走":end.hp<=0?"敗北":"終了";
        const enemies=[...new Set(battle.flatMap(x=>title(x).split("・")))].join("・");
        add(start,"戦闘",enemies+"　"+result,join([final.turn+"ターン","HP損失 "+total("hp_lost"),"回復 +"+total("hp_healed")]));
        for(let j=start;j<=i;j++){
          const a=actions[j],extra=a.effect.replace(/回復 \+\d+　?/,"");
          if(a.m.verb.endsWith("_POTION"))add(j,"ポーション",a.label,extra);
          else if(extra)add(j,"戦闘",extra);
        }
      }else if(f.offer){
        const choice=f.taken>=0?"取得　"+jp(f.offer[f.taken]):m.kind==="SINGING_BOWL"?label:f.kind==="COMBAT_REWARD"?"開かず全スキップ":"全スキップ";
        add(i,"カード報酬",choice,join([passed(f.offer.filter((_,k)=>k!==f.taken).map(jp)),effect.replace(/^追加 [^　]+　?/,"")]));
      }else if(m.verb.endsWith("_POTION")){
        add(i,"ポーション",label,effect);
      }else if(m.kind==="NEOW"){
        if(m.name||effect)add(i,"ネオー",label,join([effect,passed(others("NEOW"))]));
      }else if(m.kind==="EVENT"){
        const alt=others("EVENT");
        const exit=label==="先へ進む"||label==="立ち去る"&&s.topics.has("イベント");
        if(!exit||effect||alt.length)add(i,"イベント",label,join([effect,passed(alt)]));
      }else if(m.kind==="MATCH_SLOT"){
        add(i,"イベント",label,effect);
      }else if(f.kind==="CAMPFIRE"){
        add(i,"休憩所",label,join([effect,passed(others("CAMPFIRE"))]));
      }else if(f.kind==="SHOP"){
        if((m.kind!=="SHOP"&&m.verb!=="CONFIRM")||effect)add(i,"商人",label,effect);
      }else if(f.kind==="BOSS_RELIC"){
        add(i,"ボスレリック",label,join([effect,passed(others("BOSS_RELIC"))]));
      }else if(f.kind==="DECK_SELECT"){
        const next=actions[i+1];
        if(m.verb==="SELECT_CARD"&&i<last&&next.m.verb==="CONFIRM"&&frames[i+1].kind==="DECK_SELECT"){
          add(i,"デッキ",title(f)+"　"+label,join([effect,next.effect]));
          i++;
        }else if(m.verb==="SELECT_CARD"||effect){
          add(i,"デッキ",m.verb==="CONFIRM"?"変更確定":title(f)+"　"+label,effect);
        }
      }else if(m.verb==="CONFIRM"&&frames[i+1]?.act>f.act){
        add(i,"ルート","Act "+frames[i+1].act+" へ",effect);
        continue;
      }else if(f.kind==="COMBAT_REWARD"||f.kind==="CHEST"){
        const alt=m.kind==="SAPPHIRE_KEY"?others("RELIC"):m.kind==="RELIC"?others("SAPPHIRE_KEY"):
          m.verb==="CONFIRM"?[...others("RELIC"),...others("POTION")]:[];
        if(m.kind!=="CARD"&&(m.verb!=="CONFIRM"||effect||alt.length)){
          add(i,"報酬",label,join([effect,passed(alt)]));
        }
      }else if(effect||m.verb!=="CONFIRM"){
        add(i,"その他",label,effect);
      }
      if(frames[i+1]?.act>f.act)add(i,"ルート","Act "+frames[i+1].act+" へ");
    }
    for(const step of s.steps)if(frames[step.i].manual)add(step.i,"介入",step.label.slice(3),step.detail);
    s.rows.sort((a,b)=>a.i-b.i);
    if(event)s.topics.add("イベント");
    if(room==="SHOP"&&!s.topics.has("商人"))add(s.arrival,"商人","買い物をせずに通過");
    if(index===stages.length-1)add(last,"結果",data.win?"心臓撃破":data.hp<=0?"敗北":"ラン終了","残りHP "+data.hp);
  }
  return stages;
}

export function mountJournal(root,data,helpers){
  const stages=buildJournal(data,helpers);
  const acts=[...new Set(stages.map(s=>s.act))];
  const byStep=[];
  const row=({i,label,detail,topic,context})=>`<button type="button" data-step="${i}">
    <span>${topic??context}</span><b>${label}</b><small>${detail}</small></button>`;
  const offers=data.frames.filter(f=>f.offer),taken=offers.filter(f=>f.taken>=0).length;
  root.innerHTML=`<div class="logHeader"><div><h2>ラン履歴</h2>
    <small>${stages.length}地点　${data.frames.length}手　カード取得 ${taken}回・全スキップ ${offers.length-taken}回</small></div>
    <button id="currentFloor">再生中の階へ</button></div>
    <p>各階の行動を選ぶと、その場面で一時停止します。HPと所持金は入室前から次の階に進むまでの変化です。</p>
    <div class="logFilters">
      <select aria-label="Actで絞り込み"><option value="">全Act</option>${acts.map(n=>`<option value="${n}">Act ${n}</option>`).join("")}</select>
      <select aria-label="行動で絞り込み"><option value="">すべての行動</option>${["介入","イベント","カード報酬","戦闘","商人","休憩所","ボスレリック","デッキ","ポーション","報酬","ルート"].map(t=>`<option>${t}</option>`).join("")}</select>
      <input type="search" placeholder="敵・イベント・カード名で検索" aria-label="ラン履歴を検索">
      <output></output>
    </div>
    <div class="logStages">${stages.map(s=>`<article>
      <button type="button" class="logLocation" data-step="${s.arrival}">
        <span>Act ${s.act}　${s.floor}階</span><strong>${s.heading}</strong><span>HP ${s.hp}</span><span>${s.gold} G</span>
      </button>
      <div class="logRows">${s.rows.map(row).join("")}</div>
      <details><summary>この階の全${s.steps.length}手</summary><div class="logRows"></div></details>
    </article>`).join("")}</div>
    <p class="emptyLog" hidden>該当する階がありません。絞り込み条件を変更してください。</p>`;
  const [act,topic]=root.querySelectorAll("select"),search=root.querySelector("input");
  const articles=[...root.querySelectorAll("article")];
  for(const [j,s] of stages.entries()){
    const article=articles[j],details=article.querySelector("details");
    for(const step of s.steps)byStep[step.i]=article;
    s.text=[article.textContent,...s.steps.map(x=>x.label+" "+x.detail)].join(" ").toLowerCase();
    details.ontoggle=()=>{
      if(details.open&&!details.lastElementChild.childElementCount){
        details.lastElementChild.innerHTML=s.steps.map(row).join("");
        highlight(current);
      }
    };
  }
  function filter(){
    let count=0;
    const query=search.value.trim().toLowerCase();
    for(const [j,s] of stages.entries()){
      const visible=(!act.value||s.act===+act.value)&&(!topic.value||s.topics.has(topic.value))&&s.text.includes(query);
      articles[j].hidden=!visible;
      if(visible)count++;
    }
    root.querySelector("output").textContent=count+" / "+stages.length+"地点";
    root.querySelector(".emptyLog").hidden=!!count;
  }
  act.onchange=topic.onchange=search.oninput=filter;
  filter();
  let current=0;
  function highlight(i){
    const previous=byStep[current];
    previous?.classList.remove("current");
    previous?.querySelectorAll("[aria-current]").forEach(b=>b.removeAttribute("aria-current"));
    current=Math.min(i,byStep.length-1);
    const article=byStep[current];
    article.classList.add("current");
    article.querySelectorAll(`.logRows [data-step="${current}"]`).forEach(b=>b.setAttribute("aria-current","step"));
  }
  root.querySelector("#currentFloor").onclick=()=>{
    if(byStep[current].hidden){act.value=topic.value=search.value="";filter()}
    byStep[current].scrollIntoView({block:"center"});
  };
  return highlight;
}
