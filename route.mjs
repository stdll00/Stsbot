const symbols=["","MONSTER","ELITE","REST","SHOP","TREASURE","EVENT","BOSS","EMERALD"];
const colors=["","#ffaca1","#ec98fc","#ffaa5d","#ffdc74","#72d6fd","#b7c8ff","#ffd070","#79efac"];
const paths=[
  "",
  "M4 3l4 1 12 13-3 3L4 7ZM14 20l6-6m-2 4 4 4M4 17l4-4m5-5 4-4 4-1-1 4-4 4M4 14l6 6m-4-2-4 4",
  "M6 16C0 13 3 3 12 3s12 10 6 13v4H6ZM8 10l2 1-2 1zm8 0-2 1 2 1zm-6 7v3m4-3v3",
  "M5 13Q3 9 9 6l1 4q4-3 2-8 11 8 5 14H8Z M4 21l16-4M4 17l16 4",
  "M8 8 6 3l5 1 2-2 5 1-2 5q13 14-4 13T8 8ZM8 8h8M12 12v5m-2-3h4",
  "M3 10V7q0-3 4-3h10q4 0 4 3v13H3ZM3 10h18M10 10h4v5h-4ZM7 4v6m10-6v6",
  "M7 8C7 1 18 1 17 8c0 4-5 3-5 7m0 4v1",
  "M4 16 2 5l6 5 4-8 4 8 6-5-2 11ZM5 20h14",
  "M12 2 3 10l9 12 9-12ZM3 10h18M9 10l3-8 3 8-3 12Z"
];
function icon(id){
  return `<path class="roomIcon" stroke="${colors[id]}" d="${paths[id]}"/>`;
}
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

export function routeView(data,title,rooms,jump,visit){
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
  const rail=document.getElementById("mapRail");
  const legend=`<div class="pathLegend"><span>通過済み</span><span>この後</span><span>別ルート</span></div>
    <div class="roomLegend">${symbols.map((room,id)=>id?`<span><svg viewBox="0 0 24 24">${icon(id)}</svg>${rooms[room]}</span>`:"").join("")}</div>`;
  function graph(act,at,compact=false){
    const list=byAct.get(act)??[],map=data.maps[act];
    if(!map||!list.length)return "";
    const last=act===4?3:15;
    const row=n=>n===105?last:Math.floor(n/7);
    const now=list.find(s=>s.i===at)??list.findLast(s=>s.i<at);
    const focus=now?row(now.m.node):0;
    const top=compact?Math.min(last,Math.max(2,focus+1)):last;
    const bottom=compact?top-2:0;
    const low=list[0].floor-row(list[0].m.node);
    const height=(top-bottom)*37+48;
    const x=n=>62+(n===105?3:n%7)*41;
    const y=n=>24+(top-row(n))*37;
    const edges=[],trail=[],dots=[],labels=[];
    function edge(a,b,cls=""){
      return `<path d="M${x(a)} ${y(a)} L${x(b)} ${y(b)}" class="road ${cls}"/>`;
    }
    for(let r=bottom;r<=top;r++){
      const cy=24+(top-r)*37;
      if(now&&r===focus)edges.push(`<rect y="${cy-17}" width="336" height="34" rx="8" fill="#ffd46e15"/>`);
      labels.push(`<text x="19" y="${cy}" class="${now&&r===focus?"focusFloor":""}">${low+r}階</text>`);
    }
    map.forEach(([id,bits],n)=>{
      if(!id||row(n)>top||row(n)<bottom)return;
      const stage=list.find(s=>row(s.m.node)===row(n));
      const option=stage?.choices.find(m=>m.node===n);
      const picked=stage?.m.node===n;
      const here=picked&&stage===now;
      if(row(n)<top){
        if(row(n)===last-1)edges.push(edge(n,105));
        else for(let d=0;d<3;d++)if(bits&(1<<d))edges.push(edge(n,n+6+d));
      }
      const cls=here?"here":picked?(stage.i<at?"visited":"future"):option?"alt":"remote";
      const label=(low+row(n))+"階 "+(option?where(option):rooms[symbols[id]])+(picked?"　"+stage.arrive+"へ移動":option?"　このルートを試す":"");
      const action=option?`role="button" tabindex="0" data-route="${stage.i}" ${picked?"":`data-alternative="${option.id}"`} aria-label="${label}"`:"";
      dots.push(`<g class="mapNode ${cls}" transform="translate(${x(n)} ${y(n)})" ${action}>
        <title>${label}</title><circle r="17" fill="transparent"/>
        <circle r="14" class="pin"/><g transform="translate(-9 -9) scale(.75)">${icon(id)}</g>
        ${here?'<circle r="17" class="halo"/>':""}</g>`);
    });
    for(let j=1;j<list.length;j++){
      const a=list[j-1],b=list[j];
      if(row(a.m.node)<bottom||row(b.m.node)>top)continue;
      trail.push(edge(a.m.node,b.m.node,b.i<=at?"walked":"planned"));
    }
    return `<svg class="mapPlot" viewBox="0 0 336 ${height}" aria-label="Act ${act} のルート。下の階から上へ進みます。">
      ${edges.join("")}${trail.join("")}${dots.join("")}${labels.join("")}</svg>`;
  }
  function activate(e){
    const node=e.target.closest("[data-route]");
    if(!node)return false;
    if(dialog.open)dialog.close();
    const i=+node.dataset.route;
    visit(i,node.hasAttribute("data-alternative")?+node.dataset.alternative:undefined);
    return true;
  }
  function key(e){
    if((e.key==="Enter"||e.key===" ")&&activate(e))e.preventDefault();
  }
  rail.onkeydown=dialog.onkeydown=key;
  rail.onclick=e=>{
    if(!activate(e)&&e.target.closest("button"))document.getElementById("showTrail").click();
  };
  let stamp;
  let position=0;
  function open(tab,act){
    const list=byAct.get(act)??[];
    const row=(i,left,right)=>`<button data-jump="${i}" ${position===i?"aria-current=true":""}><b>${left}</b><span>${right}</span></button>`;
    dialog.innerHTML=`<div class="journeyHead"><button data-tab="map" aria-pressed="${tab==="map"}">ルート</button>
      <button data-tab="hp" aria-pressed="${tab==="hp"}">回復・休憩</button><button id="closeTrip" aria-label="閉じる">×</button></div>`+
      (tab==="map"?`<div class="acts">${[...byAct.keys()].map(n=>`<button data-act="${n}" aria-pressed="${act===n}">Act ${n}</button>`).join("")}</div>
      <p>下から上へ進みます。金色は再生位置。緑のマスで移動、白い点線のマスで別の道を試せます。</p>
      <div class="mapFull"><div class="mapSheet">${graph(act,position)}${legend}</div>
      <div class="tripRows">${list.map(s=>row(s.i,caption(s),s.choices.length>1?"見送り　"+s.choices.filter(m=>m!==s.m).map(where).join("、"):"一本道")).join("")}</div></div>`:
      `<p>HPの実際の変化です。回復量には最大HPの増加に伴う分も含みます。行を選ぶとその場面へ移動します。</p><div class="tripRows heals">${frames.map((f,i)=>{
        const change=recovery(frames,i,data);
        return change?row(i,f.floor+"階",change):"";
      }).join("")||"回復・休憩はまだありません"}</div>`);
    dialog.onclick=e=>{
      if(activate(e))return;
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
    graph,where,activate,key,
    update(i){
      position=i;
      const f=frames[Math.min(i,frames.length-1)],m=chosen(f);
      const stage=m.kind==="MAP"?stops.find(t=>t.i===i):byFloor.get(f.floor);
      const act=stage?.act??(byAct.has(f.act)?f.act:byAct.keys().next().value);
      const route=document.getElementById("showTrail"),hp=document.getElementById("showHP");
      const focus=stage??byAct.get(act)?.findLast(s=>s.i<i);
      const key=act+"-"+focus?.i;
      if(stamp!==key){
        stamp=key;
        rail.innerHTML=`<div class="railTitle"><b>Act ${act??f.act}　ルート</b><button>全体図 ↗</button></div>
          ${graph(act,i)}${legend}
          <p>下から上へ進みます。緑のマスで移動、白い点線のマスで別の道を試せます。</p>`;
      }
      route.textContent="地図　"+(stage?caption(stage):f.floor+"階 "+title(f))+"　›";
      route.onclick=()=>open("map",act);
      const recent=recovery(frames,Math.min(i,frames.length-1),data)||(i?recovery(frames,i-1,data):"");
      hp.textContent=(recent||"回復・休憩の履歴")+"　›";
      hp.classList.toggle("activeHeal",!!recent);
      hp.onclick=()=>open("hp",act);
    }
  };
}
