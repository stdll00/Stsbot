// The site runs only the checkpoints under models. History also includes offline experiments.
const statuses={live:"公開中",research:"検証中",past:"旧版"};
const el=id=>document.getElementById(id);
const number=new Intl.NumberFormat("ja-JP",{maximumFractionDigits:4});
let current,previous,archive,latest;

export const isVersion=v=>typeof v==="string"&&/^v\d+(?:\.\d+){1,3}$/.test(v);
const release=(hero,old)=>(old==="archive"?archive:old?previous:current)?.[hero];
export const modelVersion=(hero,old=false)=>release(hero,old)?.version??"";
export const modelHash=(hero,old=false)=>release(hero,old)?.sha256??"";
export const modelSearch=(hero,old=false)=>release(hero,old)?.search;
export const exampleSeed=hero=>current?.[hero]?.example??"";
export const heartExample=hero=>current?.[hero]?.heartExample??"";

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
  const family=model.family+(model.search?.act3?" + 第3幕・終盤の先読み":model.search?" + 先読み":"");
  card.append(node("b",label),node("code",model.version),node("small",family+" ・ "+model.date.replaceAll("-",".")));
  card.title="SHA-256  "+model.sha256;
  return card;
}
function changes(entry,heroes){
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
export function setupVersions({models,history,previous:prior,archive:older,revision},heroes){
  if(!Object.keys(heroes).every(k=>isVersion(models[k]?.version))||!history.length)return;
  el("publishedModels").replaceChildren(...Object.entries(heroes).map(([k,label])=>checkpoint(k,label,models[k])));
  el("versionTimeline").replaceChildren(...history.map(entry=>changes(entry,heroes)));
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
