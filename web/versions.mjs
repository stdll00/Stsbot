// The site runs only the checkpoints under models. History also includes offline experiments.
const statuses={live:"公開中",research:"検証中",past:"旧版"};
const el=id=>document.getElementById(id);
const number=new Intl.NumberFormat("ja-JP",{maximumFractionDigits:4});
let current,previous,archive,latest;

export const isVersion=v=>typeof v==="string"&&/^v\d+(?:\.\d+){1,3}$/.test(v);
function release(hero,old){
  if(!old)return current?.[hero];
  if(old===true||old===previous?.[hero]?.version)return previous?.[hero];
  return archive?.[hero]?.find(model=>model.version===old);
}
export const comparisonVersions=hero=>[previous?.[hero],...archive?.[hero]??[]].filter(Boolean).map(r=>r.version);
export const modelVersion=(hero,old=false)=>release(hero,old)?.version??"";
export const modelHash=(hero,old=false)=>release(hero,old)?.sha256??"";
export const modelSearch=(hero,old=false)=>release(hero,old)?.search;
export const exampleSeed=hero=>current?.[hero]?.example??"";
export const examples=hero=>current?.[hero]?.examples??[];

function node(tag,text,style){
  const item=document.createElement(tag);
  if(text!=null)item.textContent=text;
  if(style)item.className=style;
  return item;
}
function metadata(entry,heroes){
  const row=node("div",null,"versionMeta");
  const status=node("span",entry.retired?.length?"一部公開中":statuses[entry.status],"versionState");
  status.dataset.status=entry.status;
  const label=Array.isArray(entry.hero)?entry.hero.length+"キャラ":heroes[entry.hero]??"全キャラ";
  row.append(status,node("b",label),node("code",entry.version));
  return row;
}
function checkpoint(hero,label,model){
  const card=node("div");
  card.dataset.character=hero;
  const family=model.family+(model.search?.city?" + 第2〜4幕の先読み":model.search?.act3?" + 第3幕・終盤の先読み":model.search?" + 先読み":"");
  card.append(node("b",label),node("code",model.version),node("small",family+" ・ "+model.date.replaceAll("-",".")));
  card.title="SHA-256  "+model.sha256;
  return card;
}
function benchmark(data,heroes){
  const root=el("versionBench");
  if(!data)return;
  const {hero,count,versions,stages}=data;
  const header=node("div",null,"benchHeader"),picker=node("select");
  const label=node("h3",heroes[hero]+"の歴代モデル");
  picker.setAttribute("aria-label","歴代モデルの比較指標");
  for(const stage of stages)picker.add(new Option(stage.label,stage.floor));
  picker.value="34";
  header.append(label,picker);
  const note=node("p",`PCで同じ${number.format(count)}シードを比較。A20H、ネオー開始。棒の長さは指標ごとの最大値が基準です。各行を押すと前の版との差が分かります。`);
  const bars=node("div",null,"benchBars"),detail=node("p",null,"benchDetail");
  detail.setAttribute("role","status");
  let selected=versions.length-1;
  function draw(){
    const {label,rows}=stages[picker.selectedIndex];
    const max=Math.max(1,...rows.map(r=>r[0]));
    bars.replaceChildren();
    for(const [i,version] of versions.entries()){
      const total=rows[i][0];
      const bar=node("button"),track=node("span"),fill=node("i");
      bar.type="button";
      bar.setAttribute("aria-pressed",String(i===selected));
      bar.onclick=()=>{
        selected=i;
        update();
      };
      fill.style.width=100*total/max+"%";
      track.append(fill);
      bar.append(node("code",version),track,node("b",number.format(total)+"回"),node("small",number.format(100*total/count)+"%"));
      bars.append(bar);
    }
    function update(){
      for(const [i,bar] of [...bars.children].entries())bar.setAttribute("aria-pressed",String(i===selected));
      const [,gained,lost]=rows[selected],net=gained-lost;
      detail.textContent=selected
        ?`${versions[selected-1]} → ${versions[selected]}　${label} ${net>0?"+":""}${number.format(net)}回。新たに達成したシードは${number.format(gained)}件、達成できなくなったシードは${number.format(lost)}件です。`
        :`${versions[0]} は初回公開版です。${label}は${number.format(count)}件中${number.format(rows[0][0])}件でした。`;
    }
    update();
  }
  picker.onchange=draw;
  root.replaceChildren(header,note,bars,detail);
  root.hidden=false;
  draw();
}
function changes(entry,heroes,model){
  const row=node("article"),head=metadata(entry,heroes);
  const date=node("time",entry.date.replaceAll("-","."));
  date.dateTime=entry.date;
  if(entry.model)head.append(node("small",entry.model));
  head.append(date);
  row.dataset.status=entry.status;
  row.append(head,node("h4",entry.title),node("p",entry.summary));
  if(entry.retired?.length){
    const live=Object.keys(heroes).filter(h=>(entry.hero==="all"||entry.hero.includes(h))&&!entry.retired.includes(h));
    row.append(node("small",live.map(h=>heroes[h]).join("・")+"で現在も使用中","versionSample"));
  }
  if(entry.metrics?.length){
    const box=node("div",null,"versionMetrics");
    for(const {label,before,after,unit} of entry.metrics){
      const stat=node("div");
      stat.append(node("small",label),node("span",number.format(before)+" → "),
        node("strong",number.format(after)),node("small",unit));
      box.append(stat);
    }
    row.append(box);
  }
  if(entry.sample)row.append(node("small",entry.sample,"versionSample"));
  if(model?.examples?.length&&model.version===entry.version){
    const example=model.examples[0];
    const replay=node("a",example.from+" と比較したプレイ例を見る →","versionReplay");
    replay.href="#compare/"+example.seed;
    replay.onclick=()=>el("versions").close();
    row.append(replay);
  }
  if(entry.url?.startsWith("https://")){
    const link=node("a","詳細を見る ↗");
    link.href=entry.url;
    link.rel="noopener";
    link.target="_blank";
    row.append(link);
  }
  return row;
}
export function showVersions(){
  const dialog=el("versions");
  if(!current||dialog.open)return;
  dialog.showModal();
  dialog.querySelector(".versionsBody").scrollTop=0;
}
export function setupVersions({models,history,previous:prior,archive:older,revision,benchmark:measurements},heroes){
  if(!Object.keys(heroes).every(k=>isVersion(models[k]?.version))||!history.length)return;
  el("publishedModels").replaceChildren(...Object.entries(heroes).map(([k,label])=>checkpoint(k,label,models[k])));
  benchmark(measurements,heroes);
  el("versionTimeline").replaceChildren(...history.map(entry=>changes(entry,heroes,models[entry.hero])));
  if(/^[a-f0-9]{40}$/.test(revision)){
    const source=node("a","サイトのソース · "+revision.slice(0,7)+" ↗");
    source.href="https://github.com/stdll00/Stsbot/commit/"+revision;
    source.target="_blank";
    source.rel="noopener";
    el("versionTimeline").after(source);
  }
  current=models;
  previous=prior;
  archive=older;
  latest=history.find(entry=>entry.status==="live");
  el("openVersions").hidden=false;
  el("openVersions").onclick=showVersions;
  el("versions").onclose=()=>{
    if(location.hash==="#versions")window.history.replaceState(null,"","#home");
  };
}
export function releaseNote(button,heroes){
  if(!latest)return;
  button.hidden=false;
  const heading=node("span",null,"releaseTitle");
  heading.append(metadata(latest,heroes),node("b",latest.title));
  button.prepend(heading);
  if(latest.metrics?.length){
    const chart=node("span",null,"releaseChart");
    const max=Math.max(...latest.metrics.flatMap(m=>[m.before,m.after]),1);
    for(const {label,before,after,unit} of latest.metrics){
      const item=node("span");
      item.append(node("small",label),node("span",number.format(before)+" → "),
        node("strong",number.format(after)+unit));
      for(const value of [before,after]){
        const bar=node("i");
        bar.style.width=(100*value/max)+"%";
        item.append(bar);
      }
      chart.append(item);
    }
    heading.after(chart);
    button.append(node("small",latest.sample,"releaseSample"));
  }
  button.onclick=showVersions;
}
export function describeModel(label,hero){
  if(!current)return;
  label.textContent=hero==="all"?"キャラ別モデル":current[hero].family+" "+current[hero].version;
}
