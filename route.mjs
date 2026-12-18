const symbols=["","戦","強","休","店","宝","？","王","鍵"];
const chosen=f=>f.moves.find(m=>m.id===f.chosen);
export function recovery(frames,i,end){
  const f=frames[i],m=chosen(f),n=frames[i+1]??end;
  const healed=f.healed??f.effect?.hp_healed??0;
  const gain=Math.max(0,(n.max??f.max)-f.max);
  const rest=m.name==="RestOption";
  if(!healed&&!rest&&!gain&&f.kind!=="CAMPFIRE")return "";
  const reason=f.kind==="CAMPFIRE"?(rest?"休憩":m.name==="SmithOption"?"鍛冶":"思い出す"):
    n.act>f.act?"Act移行":m.kind==="MAP"?"入室時":f.effect?.combat_won?"戦闘終了":f.enemies?"戦闘中":"イベント・報酬";
  const hp=healed?("回復 +"+healed):rest&&f.hp===f.max?"満タンで回復 0":"回復なし";
  return reason+"　"+hp+(gain?"（最大HP +"+gain+"）":"")+"　"+f.hp+" → "+n.hp;
}

export function routeView(data,title,rooms,jump){
  const frames=data.frames,byAct=new Map(),byFloor=new Map(),stops=[];
  for(const [i,f] of frames.entries()){
    const m=chosen(f);
    if(m.kind!=="MAP")continue;
    const next=frames[i+1];
    if(!next)continue;
    const stage={i,act:f.act,floor:next.floor,m,arrive:title(next),choices:f.moves.filter(x=>x.kind==="MAP")};
    if(!byAct.has(f.act))byAct.set(f.act,[]);
    byAct.get(f.act).push(stage);
    byFloor.set(stage.floor,stage);
    stops.push(stage);
  }
  const dialog=document.getElementById("journey");
  function where(m){
    return (m.node===105?"":(m.arg+1)+"列目 ")+(rooms[m.name]??"特殊");
  }
  function caption(stage){
    return stage.floor+"階 "+where(stage.m)+(stage.arrive&&stage.arrive!==rooms[stage.m.name]?" → "+stage.arrive:"");
  }
  function graph(act,at,compact=false){
    const all=byAct.get(act)??[],map=data.maps[act];
    if(!map)return "";
    const now=all.find(x=>x.i===at)??all.filter(x=>x.i<at).at(-1);
    const last=act===4?3:15;
    const row=n=>n===105?last:Math.floor(n/7);
    const focus=now?row(now.m.node):0;
    const top=compact?Math.min(last,Math.max(2,focus+1)):last;
    const bottom=compact?Math.max(0,top-2):0;
    const h=(top-bottom)*40+48;
    const x=n=>66+(n===105?3:n%7)*42;
    const y=n=>24+(top-row(n))*40;
    const edges=[],path=[],dots=[],labels=[];
    function edge(a,b,active){
      return `<path d="M${x(a)} ${y(a)} L${x(b)} ${y(b)}" class="${active?"walked":""}"/>`;
    }
    for(let r=bottom;r<=top;r++){
      const stage=all.find(t=>row(t.m.node)===r);
      if(stage)labels.push(`<text x="20" y="${24+(top-r)*40}">${stage.floor}階</text>`);
    }
    map.forEach(([symbol,bits],n)=>{
      if(!symbol||row(n)>top||row(n)<bottom)return;
      const stage=all.find(t=>t.m.node===n);
      if(row(n)<top){
        if(row(n)===last-1)edges.push(edge(n,105));
        else for(let d=0;d<3;d++)if(bits&(1<<d))edges.push(edge(n,n+6+d));
      }
      const option=now?.choices.some(m=>m.node===n);
      const active=stage&&(!compact||stage.i<=at);
      const cls=active?(stage===now?"here":"visited"):option?"alt":"";
      dots.push(`<g class="${cls}" transform="translate(${x(n)} ${y(n)})">
        <circle r="${cls==="here"?16:13}"/><text>${symbols[symbol]}</text></g>`);
    });
    for(let j=1;j<all.length;j++){
      const a=all[j-1],b=all[j];
      if(row(a.m.node)<bottom||row(b.m.node)>top||compact&&b.i>at)continue;
      path.push(edge(a.m.node,b.m.node,true));
    }
    return `<svg class="mapPlot" viewBox="0 0 346 ${h}" role="img" aria-label="Act ${act} のルート。下の階から上へ進みます。">
      ${edges.join("")}${path.join("")}${dots.join("")}${labels.join("")}</svg>`;
  }
  let position=0;
  function open(tab,act){
    const list=byAct.get(act)??[];
    const row=(i,left,right)=>`<button data-jump="${i}" ${position===i?"aria-current=true":""}><b>${left}</b><span>${right}</span></button>`;
    dialog.innerHTML=`<div class="journeyHead"><button data-tab="map" aria-pressed="${tab==="map"}">ルート</button>
      <button data-tab="hp" aria-pressed="${tab==="hp"}">回復・休憩</button><button id="closeTrip" aria-label="閉じる">×</button></div>`+
      (tab==="map"?`<div class="acts">${[...byAct.keys()].map(n=>`<button data-act="${n}" aria-pressed="${act===n}">Act ${n}</button>`).join("")}</div>
      <p>下から上へ進みます。緑は選んだ道、金色は再生位置です。一覧から各分岐に戻れます。</p>
      <div class="mapFull"><div>${graph(act,position)}<p>戦 通常戦　強 エリート　鍵 強化エリート<br>休 休憩所　店 商人　宝 宝箱　王 ボス</p></div>
      <div class="tripRows">${list.map(s=>row(s.i,caption(s),s.choices.length>1?"見送り　"+s.choices.filter(m=>m!==s.m).map(where).join("、"):"一本道")).join("")}</div></div>`:
      `<p>HPの実際の変化です。回復量には最大HPの増加に伴う分も含みます。行を選ぶとその場面へ移動します。</p><div class="tripRows heals">${frames.map((f,i)=>{
        const change=recovery(frames,i,data);
        return change?row(i,f.floor+"階",change):"";
      }).join("")||"回復・休憩はまだありません"}</div>`);
    dialog.onclick=e=>{
      const b=e.target.closest("button");
      if(!b)return;
      if(b.dataset.tab)return open(b.dataset.tab,act);
      if(b.dataset.act)return open("map",Number(b.dataset.act));
      dialog.close();
      if(b.dataset.jump)jump(Number(b.dataset.jump));
    };
    if(!dialog.open)dialog.showModal();
    dialog.scrollTop=0;
  }
  return {
    graph,where,
    update(i){
      position=i;
      const f=frames[Math.min(i,frames.length-1)],m=chosen(f);
      const stage=m.kind==="MAP"?stops.find(t=>t.i===i):byFloor.get(f.floor);
      const act=stage?.act??(byAct.has(f.act)?f.act:byAct.keys().next().value);
      const route=document.getElementById("showTrail"),hp=document.getElementById("showHP");
      route.textContent="ルート　"+(stage?caption(stage):f.floor+"階 "+title(f))+"　›";
      route.onclick=()=>open("map",act);
      const recent=recovery(frames,Math.min(i,frames.length-1),data)||(i?recovery(frames,i-1,data):"");
      hp.textContent=(recent||"回復・休憩の履歴")+"　›";
      hp.classList.toggle("activeHeal",!!recent);
      hp.onclick=()=>open("hp",act);
    }
  };
}
