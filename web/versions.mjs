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
  const family=model.family+(model.search?.protection?" + 鍵・生存判断":model.search?.act3?" + 第2〜4幕の先読み":model.search?.city?" + 第2幕の先読み":"");
  card.append(node("b",label),node("code",model.version),node("small",family+" ・ "+model.date.replaceAll("-",".")));
  card.title="SHA-256  "+model.sha256;
  return card;
}
function benchmark(data,heroes,comparisons=[],audit=[]){
  const root=el("versionBench");
  if(!data)return;
  const published=[data,...comparisons];
  const sets={published,fixed:audit.filter(d=>d.panel==="fixed"),fresh:audit.filter(d=>d.panel==="fresh")};
  let cohorts=published;
  const header=node("div",null,"benchHeader"),picker=node("select"),group=node("select");
  const tabs=node("div",null,"benchSets");
  tabs.setAttribute("role","group");
  tabs.setAttribute("aria-label","評価シード");
  for(const [panel,label] of [["published","公開時"],["fixed","固定シード"],["fresh","新規抽選"]]){
    if(!sets[panel].length)continue;
    const tab=node("button",label);
    tab.type="button";
    tab.dataset.panel=panel;
    tab.onclick=()=>switchPanel(panel);
    tabs.append(tab);
  }
  group.setAttribute("aria-label","キャラと比較対象");
  group.id="benchGroup";
  function switchPanel(panel){
    const previous=cohorts[group.selectedIndex],stage=picker.value;
    cohorts=sets[panel];
    for(const tab of tabs.children)tab.setAttribute("aria-pressed",String(tab.dataset.panel===panel));
    group.replaceChildren();
    for(const [i,cohort] of cohorts.entries()){
      const scope=cohort.versions.length===2?"新旧2版":"歴代"+cohort.versions.length+"版";
      group.add(new Option(heroes[cohort.hero]+"・"+scope,i));
      if(previous?.hero===cohort.hero&&cohort.versions.length===2)group.selectedIndex=i;
    }
    switchGroup(stage);
  }
  picker.id="benchStage";
  picker.setAttribute("aria-label","モデルの比較指標");
  header.append(group,picker);
  const note=node("p"),method=node("a","抽選方法と全ランの記録 ↗","benchMethod");
  method.href="https://github.com/stdll00/Stsbot/tree/master/experiments/generalization-v1.7";
  method.target="_blank";
  method.rel="noopener";
  const bars=node("div",null,"benchBars"),detail=node("p",null,"benchDetail");
  detail.setAttribute("role","status");
  let selected;
  function switchGroup(stage){
    const {hero,count,versions,stages,panel}=cohorts[group.selectedIndex];
    picker.replaceChildren(...stages.map(s=>new Option(s.label,s.floor)));
    picker.value=stage||(hero==="ironclad"?"57":"34");
    selected=versions.length-1;
    method.hidden=!panel;
    const info=panel==="fresh"?"公開後に新しく抽選した評価専用のランです。学習や設定の調整には使っていません。"
      :panel==="fixed"?"毎回同じ条件で動作を確認する少数のランです。成績は新規抽選と分けて表示します。"
      :"棒の長さは指標ごとの最大値が基準です。各行を押すと前の版との差が分かります。";
    note.textContent=`A20H、ネオー開始。PCで同じ${number.format(count)}シードを比較。${info}`;
    draw();
  }
  function draw(){
    const {count,versions,stages}=cohorts[group.selectedIndex];
    const {label,rows,interval}=stages[picker.selectedIndex];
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
        :`${versions[0]} を比較の基準にしています。${label}は${number.format(count)}件中${number.format(rows[0][0])}件でした。`;
      if(selected&&cohorts[group.selectedIndex].panel==="fresh"){
        const signed=value=>(value>0?"+":"")+value.toFixed(2);
        const range=interval?`達成率の差は${signed(100*net/count)}ポイント。95%区間は${interval.map(signed).join("〜")}ポイントです。`
          :"結果が変わった例が少なく、差の大きさは判断できません。";
        detail.append(node("small",range,"benchRange"));
      }
    }
    update();
  }
  group.onchange=()=>switchGroup();
  picker.onchange=draw;
  root.replaceChildren(node("h3","モデル別の到達数"),tabs,header,note,bars,detail,method);
  root.hidden=false;
  switchPanel("published");
}
function changes(entry,heroes,models){
  const model=models[entry.hero];
  function replayLink(example,label){
    const replay=node("a",label+" →","versionReplay");
    replay.href="#compare/"+example.seed;
    replay.onclick=()=>el("versions").close();
    return replay;
  }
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
    const box=node("div",null,entry.hero==="all"?"versionMetrics allHeroes":"versionMetrics");
    for(const {hero,label,before,after,unit,count} of entry.metrics){
      const stat=node("div");
      if(hero)stat.append(node("b",heroes[hero]),node("small",label+" / "+number.format(count)+"件"));
      else stat.append(node("small",label));
      stat.append(node("span",number.format(before)+" → "),
        node("strong",number.format(after)),node("small",unit));
      if(hero&&models[hero].version===entry.version){
        const sample=models[hero].examples[0];
        stat.append(replayLink(sample,sample.from+" と比較"));
      }
      box.append(stat);
    }
    row.append(box);
  }
  if(entry.sample)row.append(node("small",entry.sample,"versionSample"));
  const archived=model?.examples?.find(item=>item.to===entry.version);
  if(archived)row.append(replayLink(archived,archived.from+" と比較したプレイ例を見る"));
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
export function setupVersions({models,history,previous:prior,archive:older,revision,benchmark:measurements,comparisons,seedAudit},heroes){
  if(!Object.keys(heroes).every(k=>isVersion(models[k]?.version))||!history.length)return;
  el("publishedModels").replaceChildren(...Object.entries(heroes).map(([k,label])=>checkpoint(k,label,models[k])));
  benchmark(measurements,heroes,comparisons,seedAudit);
  el("versionTimeline").replaceChildren(...history.map(entry=>changes(entry,heroes,models)));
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
    const common=Math.max(...latest.metrics.flatMap(m=>[m.before,m.after]),1);
    if(latest.hero==="all")chart.classList.add("allHeroes");
    for(const {hero,label,before,after,unit,count} of latest.metrics){
      const item=node("span");
      const max=hero?Math.max(before,after,1):common;
      if(hero)item.append(node("b",heroes[hero]));
      item.append(node("small",hero?label+" / "+number.format(count)+"件":label),node("span",number.format(before)+" → "),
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
