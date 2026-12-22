// Standard runs use models. A trial can only be launched in the comparison view.
const statuses={live:"公開中",research:"検証中",past:"旧版"};
const el=id=>document.getElementById(id);
const number=new Intl.NumberFormat("ja-JP",{maximumFractionDigits:4});
let current,previous,archive,latest,trials,doubles,combined,horizon,supplies,wins;

export const isVersion=v=>typeof v==="string"&&/^v\d+(?:\.\d+){1,3}$/.test(v);
function release(hero,old){
  if(!old||old===current?.[hero]?.version)return current?.[hero];
  if(old===trials?.[hero]?.version)return trials[hero];
  if(old===doubles?.[hero]?.version)return doubles[hero];
  if(old===combined?.[hero]?.version)return combined[hero];
  if(old===horizon?.[hero]?.version)return horizon[hero];
  if(old===supplies?.[hero]?.version)return supplies[hero];
  if(old===true||old===previous?.[hero]?.version)return previous?.[hero];
  return archive?.[hero]?.find(model=>model.version===old);
}
export function comparisonsFor(hero){
  const active=current?.[hero]?.version;
  const choices=[previous?.[hero],...archive?.[hero]??[]].filter(Boolean)
    .map(({version})=>({key:version,from:version,label:version}));
  function add(release,from,kind,label,key=release?.version){
    if(release)choices.push({key,from,to:release.version,kind,label:from+" → "+release.version+" "+label});
  }
  add(trials?.[hero],active,"trial","検証版",active);
  add(doubles?.[hero],active,"double","連戦");
  add(combined?.[hero],doubles?.[hero]?.version,"combined","連戦＋終盤");
  const test=horizon?.[hero];
  add(test,test?.from,"horizon",hero==="watcher"?"心臓戦":"33階");
  add(supplies?.[hero],test?.version,"supplies","デッキとHP温存");
  return choices;
}
export const modelVersion=(hero,old=false)=>release(hero,old)?.version??"";
export const modelHash=(hero,old=false)=>release(hero,old)?.sha256??"";
export const modelSearch=(hero,old=false)=>release(hero,old)?.search;
export const exampleSeed=hero=>current?.[hero]?.example??"";
export const examples=hero=>[...current?.[hero]?.examples??[],...trials?.[hero]?.examples??[],...doubles?.[hero]?.examples??[],...combined?.[hero]?.examples??[],...horizon?.[hero]?.examples??[],...supplies?.[hero]?.examples??[]];
export const versionStatus=(hero,v)=>v&&[trials,doubles,combined,horizon,supplies].some(set=>set?.[hero]?.version===v)?"検証版":v===modelVersion(hero)?"公開中":"旧版";

export function showWins(root,heroes){
  if(!wins)return;
  const list=node("div",null,"winList");
  for(const [hero,entry] of Object.entries(wins)){
    const card=node("a");
    card.href="#compare/"+entry.seed;
    card.dataset.hero=hero;
    card.setAttribute("aria-label",heroes[hero]+" "+entry.version+" の心臓撃破を比較");
    const version=node("small",entry.version+" "+versionStatus(hero,entry.version));
    const hp=node("strong",String(entry.hp));
    const score=node("span","残りHP ");
    score.append(hp);
    const path=node("div",null,"winPath");
    path.setAttribute("aria-hidden","true");
    for(const value of entry.heart){
      const bar=node("i");
      bar.style.height=100*value/entry.heart[0]+"%";
      path.append(bar);
    }
    path.title="各ターン開始時の心臓のHP　"+entry.heart.join(" → ");
    const stats=node("small",null,"winStats");
    stats.append(node("span",number.format(entry.decisions)+"手"),node("span","心臓戦 "+entry.heart.length+"ターン"));
    card.append(node("b",heroes[hero]),version,path,score,stats,node("span","比較を開く →","winMore"));
    list.append(card);
  }
  root.replaceChildren(node("h2","心臓を倒したラン"),node("p","A20Hでネオーから完走した例です。棒は各ターン最初の行動時点での心臓のHPです。"),list,
    node("p","v1.8 は終盤の先読みを増やした検証版です。選んだ勝例は端末の戦績には入りません。"));
  const audit=node("p","追加のランダム4,096シードで、ウォッチャーは両版とも1勝。勝ったのは別々のシードでした。");
  const loss=node("a","公開版だけが勝った例 →");
  loss.href="#compare/5AVAEENDXTX7F";
  audit.append(loss);
  const latestTrial=node("a","v1.9 のボス連戦を3組の新規シードで比較 →","doubleLink");
  latestTrial.href="#double";
  const win=combined?.watcher?.examples[0];
  const followup=node("div",null,"followupWin");
  if(win){
    const link=node("a","ウォッチャーの撃破を見る →");
    link.href="#compare/"+win.seed;
    followup.append(node("b","v1.9.1 追加検証"),node("span","ボス連戦と終盤の先読みを組み合わせ、心臓を撃破。残りHP20。"),link);
  }
  root.append(audit,followup,latestTrial);
  root.hidden=false;
}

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
function benchmark(data,heroes,comparisons=[],audit=[],trial=[],double=[],followup={},horizon=[],tests={}){
  const root=el("versionBench");
  if(!data)return;
  const published=[data,...comparisons];
  const sets={published,trial,double,horizon,fixed:audit.filter(d=>d.panel==="fixed"),fresh:audit.filter(d=>d.panel==="fresh")};
  let cohorts=published;
  const header=node("div",null,"benchHeader"),picker=node("select"),group=node("select");
  const tabs=node("div",null,"benchSets");
  tabs.setAttribute("role","group");
  tabs.setAttribute("aria-label","評価シード");
  for(const [panel,label] of [["published","公開時"],["fixed","固定シード"],["fresh","新規抽選"],["trial","v1.8"],["double","v1.9"],["horizon","v1.10"]]){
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
      const scope=cohort.versions.length===1?"標準版":cohort.versions.length===2?"新旧2版":"歴代"+cohort.versions.length+"版";
      group.add(new Option(heroes[cohort.hero]+"・"+scope,i));
      if(previous?.hero===cohort.hero&&cohort.versions.length===2)group.selectedIndex=i;
    }
    if(panel==="double"&&!cohorts.some(c=>c.hero===previous?.hero&&c.versions.length===2))
      group.selectedIndex=cohorts.findIndex(c=>c.hero==="watcher");
    if(panel==="horizon"&&cohorts[group.selectedIndex].versions.length===1)
      group.selectedIndex=cohorts.findIndex(c=>c.hero==="silent");
    switchGroup(panel==="double"?"55":panel==="trial"?"57":stage);
  }
  picker.id="benchStage";
  picker.setAttribute("aria-label","モデルの比較指標");
  header.append(group,picker);
  const note=node("p"),method=node("a","抽選方法と全ランの記録 ↗","benchMethod");
  method.target="_blank";
  method.rel="noopener";
  const bars=node("div",null,"benchBars"),detail=node("p",null,"benchDetail");
  const draws=node("div",null,"benchDraws"),extra=node("div",null,"followupWin");
  detail.setAttribute("role","status");
  let selected;
  function switchGroup(stage){
    const {hero,count,versions,stages,panel}=cohorts[group.selectedIndex];
    picker.replaceChildren(...stages.map(s=>new Option(s.label,s.floor)));
    picker.value=cohorts[group.selectedIndex].primary||stage||(panel==="double"&&versions.length>1?"55":panel==="double"||panel==="trial"||hero==="ironclad"?"57":"34");
    if(picker.selectedIndex<0)picker.selectedIndex=0;
    selected=versions.length-1;
    method.hidden=!panel;
    method.href="https://github.com/stdll00/Stsbot/tree/master/experiments/"+(panel==="horizon"?"search-v1.10":panel==="double"?"double-boss":panel==="trial"?"browser-v1.8":"generalization-v1.7");
    const spec=tests[hero],target=hero==="watcher"?"心臓戦":"33階のボス戦";
    const info=panel==="horizon"?(spec
      ?`新規抽選の2組で比較。v1.10 は${target}で${spec.budget.trials}通りの山札を使い、${spec.budget.turns}ターン先まで読みます。主指標は${hero==="watcher"?"心臓撃破":"第3幕進出"}です。`
      :"各組の先頭12シードで標準版の動作を確認しました。判断は変更していません。")
      :panel==="double"?(versions.length===1
      ?"このキャラでは判断を変更していません。同じ抽選群で標準版を確認しました。"
      :"新たに抽選した3組で、50・51階の連戦に専用モデルを加えた効果を比較。主な指標は55階への到達です。")
      :panel==="trial"?"検証版のために新たに2組抽選しました。サイレントは過去の記録で検証したため集計対象外です。"
      :panel==="fresh"?"公開後に新しく抽選した評価専用のランです。学習や設定の調整には使っていません。"
      :panel==="fixed"?"毎回同じ条件で動作を確認する少数のランです。成績は新規抽選と分けて表示します。"
      :"棒の長さは指標ごとの最大値が基準です。各行を押すと前の版との差が分かります。";
    note.textContent=`A20H、ネオー開始。PCで${versions.length===1?"":"同じ"}${number.format(count)}シードを${versions.length===1?"評価":"比較"}。${info}`;
    extra.replaceChildren();
    const option=panel==="double"&&followup[hero];
    extra.hidden=!option&&!(panel==="horizon"&&spec);
    if(panel==="horizon"&&spec){
      const refs=node("div",null,"trialLinks");
      for(const example of spec.examples){
        const link=node("a",example.label+" →");
        link.href="#compare/"+(example.id??example.seed);
        link.onclick=()=>el("versions").close();
        refs.append(link);
      }
      if(spec.history){
        const {starts,wins}=spec.history;
        extra.append(node("b","過去の心臓戦で確認"),
          node("span",`v1.9.1 で心臓に届いた過去${starts}件で、撃破は${wins.join(" → ")}回。上の新規抽選には含めていません。`));
      }
      extra.append(node("b",versions.join(" → ")+" の選択を見る"),refs);
    }
    if(option){
      const {starts,arrivals,lost,wins}=option.results;
      const example=option.examples[0],link=node("a",example.label+" →");
      link.href="#compare/"+example.seed;
      link.onclick=()=>el("versions").close();
      const score=(a,w)=>{
        const row=node("strong",null,"followupScore");
        row.append(node("span","心臓戦 "+a.join(" → ")+"回"),node("span","撃破 "+w.join(" → ")+"回"));
        return row;
      };
      const fresh=option.confirmation;
      extra.append(node("b","追加検証　v1.9 → "+option.version),
        node("span",`上の結果を見た後、v1.9 で第4幕に進んだ${starts}件すべてに終盤の先読みも加えました。`),
        score(arrivals,wins),
        node("span",`心臓戦に新たに届いたのは${arrivals[1]-arrivals[0]+lost}件、届かなくなったのは${lost}件です。`),link,
        node("b","別の"+number.format(fresh.starts)+"シードで再確認","confirmTitle"),
        node("span",`設定を固定してから新たに抽選。ネオーから開始し、両版とも第4幕には${fresh.act4}件が進みました。`),
        score(fresh.arrivals,fresh.wins));
    }
    draw();
  }
  function draw(){
    const {count,versions,stages}=cohorts[group.selectedIndex];
    const {label,rows,interval,draws:groups}=stages[picker.selectedIndex];
    draws.replaceChildren();
    draws.hidden=!groups;
    if(groups){
      draws.style.gridTemplateColumns=`repeat(${groups.length},minmax(0,1fr))`;
      for(const [i,values] of groups.entries()){
        const section=node("div");
        section.append(node("small",(i+1)+"組目"),node("b",values.map(v=>number.format(v)).join(" → ")+"回"));
        draws.append(section);
      }
      draws.append(node("small","各組 "+number.format(count/groups.length)+" シード ・ "+versions.join(" → ")));
    }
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
      detail.textContent=versions.length===1?`${versions[0]} の${label}は${number.format(count)}件中${number.format(rows[0][0])}件でした。`:selected
        ?`${versions[selected-1]} → ${versions[selected]}　${label} ${net>0?"+":""}${number.format(net)}回。新たに達成したシードは${number.format(gained)}件、達成できなくなったシードは${number.format(lost)}件です。`
        :`${versions[0]} を比較の基準にしています。${label}は${number.format(count)}件中${number.format(rows[0][0])}件でした。`;
      if(selected&&["fresh","trial","double","horizon"].includes(cohorts[group.selectedIndex].panel)){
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
  root.replaceChildren(node("h3","モデル別の到達数"),tabs,header,note,bars,draws,detail,method,extra);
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
function supplyBench(spec){
  if(!spec?.report)return;
  const root=el("supplyBench");
  root.hidden=false;
  const {fresh,draws,history}=spec.report;
  const title=node("h3","心臓戦に残せたHP");
  const badge=node("small","ウォッチャー　"+spec.version+" 検証版","supplyTag");
  const lead=node("p","休憩所や店で矛と盾の戦いを先読みし、デッキと買い物を決めます。55階では被ダメージとポーション消費を重く評価します。");
  const options=node("div",null,"benchSets");
  options.setAttribute("role","group");
  options.setAttribute("aria-label","第4幕の検証データ");
  const stats=node("div",null,"supplyStats");
  stats.setAttribute("aria-live","polite");
  function select(i){
    const data=[fresh,...draws,history][i];
    const fixed=data===history;
    const {count,starts,hp,wins,arrivals,potions,interval,gained,lost}=data;
    for(const [j,b] of Array.from(options.children).entries())b.setAttribute("aria-pressed",String(i===j));
    const origin=fixed?"以前の評価で第4幕に進んだ全"+starts+"件です。新規抽選には含めていません。":
        "ネオーから同じ"+number.format(count)+"シードを比較。第4幕の休憩所まで進んだ"+starts+"件が対象です。";
    const description=node("p",origin+"心臓に届かなかった場合はHPを0として平均します。");
    const table=node("table"),header=node("tr");
    header.append(node("th","第4幕"),node("th",spec.from),node("th",spec.version));
    table.append(header);
    function row(label,values){
      const line=node("tr"),head=node("th",label);
      head.scope="row";
      line.append(head,...values.map(value=>node("td",value)));
      table.append(line);
    }
    row("平均HP",hp.map(n=>(n/starts).toFixed(1)));
    row("心臓戦到達",arrivals.map(n=>n+"回"));
    row("ポーション残数",potions.map(n=>n+"本"));
    row("心臓撃破",wins.map(n=>n+"回"));
    const signed=n=>(n>0?"+":"")+n.toFixed(2);
    const summary=node("p","平均HPの差は "+signed((hp[1]-hp[0])/starts)+"（95%区間 "+interval.map(signed).join("〜")+"）。HPが増えたランは"+gained+"件、減ったランは"+lost+"件です。");
    if(interval[0]<=0&&interval[1]>=0)summary.append("差が0の可能性も残ります。");
    stats.replaceChildren(description,table,summary,node("small","ポーション残数は心臓戦に持ち込めた本数の合計です。"));
    if(data.isolated){
      const detail=node("details");
      detail.append(node("summary","変更を一つずつ試した結果"));
      for(const [j,[n,arrived,total,,kills]] of data.isolated.entries()){
        detail.append(node("p",(j?"55階の戦い方だけ":"休憩所と店の判断だけ")+"を変更すると、平均HPは"+(total/n).toFixed(1)+"、心臓戦到達は"+arrived+"回、撃破は"+kills+"回でした。"));
      }
      stats.append(detail);
    }
  }
  for(const [i,text] of ["新規合計","1組目","2組目","過去分"].entries()){
    const tab=node("button",text);
    tab.type="button";
    tab.onclick=()=>select(i);
    options.append(tab);
  }
  const replays=node("div",null,"supplyReplays");
  replays.append(node("b","判断が変わった場面を見る"));
  for(const e of spec.examples){
    const link=node("a",e.label);
    link.href="#compare/"+(e.id??e.seed);
    link.onclick=()=>el("versions").close();
    replays.append(link);
  }
  const source=node("a","評価方法と全ランの記録 ↗","benchMethod");
  source.href="https://github.com/stdll00/Stsbot/tree/master/experiments/supplies-v1.11";
  source.target="_blank";
  source.rel="noopener";
  root.replaceChildren(badge,title,lead,options,stats,replays,source);
  select(0);
}

export function showVersions(){
  const dialog=el("versions");
  if(!current||dialog.open)return;
  dialog.showModal();
  dialog.querySelector(".versionsBody").scrollTop=0;
  if(location.hash==="#v1.11"){
    const section=el("supplyBench");
    const first=section.querySelector("button");
    first?.click();
    first?.focus({preventScroll:true});
    section.scrollIntoView({block:"start"});
  }
  if(location.hash==="#double"||location.hash==="#v1.10"){
    const panel=location.hash==="#double"?"double":"horizon";
    const tab=dialog.querySelector(`button[data-panel=${panel}]`);
    tab?.click();
    if(tab){
      tab.focus({preventScroll:true});
      el("versionBench").scrollIntoView({block:"start"});
    }
  }
}
export function setupVersions({models,history,previous:prior,archive:older,revision,benchmark:measurements,comparisons,seedAudit,endgameAudit,doubleAudit,searchAudit,trial={},doubleBoss={},combinedTrial={},searchTrial={},supplyTrial={},victories},heroes){
  if(!Object.keys(heroes).every(k=>isVersion(models[k]?.version))||!history.length)return;
  el("publishedModels").replaceChildren(...Object.entries(heroes).map(([k,label])=>checkpoint(k,label,models[k])));
  supplyBench(supplyTrial.watcher);
  benchmark(measurements,heroes,comparisons,seedAudit,endgameAudit,doubleAudit,combinedTrial,searchAudit,searchTrial);
  el("versionTimeline").replaceChildren(...history.map(entry=>changes(entry,heroes,models)));
  if(/^[a-f0-9]{40}$/.test(revision)){
    const source=node("a","サイトのソース · "+revision.slice(0,7)+" ↗");
    source.href="https://github.com/stdll00/Stsbot/commit/"+revision;
    source.target="_blank";
    source.rel="noopener";
    el("versionTimeline").after(source);
  }
  current=models;
  wins=victories;
  trials={};
  for(const [hero,spec] of Object.entries(trial)){
    const model=models[hero];
    trials[hero]={...model,version:spec.version,examples:spec.examples,search:{...model.search,final:spec.final}};
  }
  doubles={};
  for(const [hero,spec] of Object.entries(doubleBoss)){
    const model=models[hero];
    doubles[hero]={...model,version:spec.version,examples:spec.examples,search:{...model.search,double:spec.config}};
  }
  combined={};
  for(const [hero,spec] of Object.entries(combinedTrial)){
    const model=doubles[hero];
    combined[hero]={...model,...spec,search:{...model.search,final:trial[hero].final}};
  }
  horizon={};
  for(const [hero,spec] of Object.entries(searchTrial)){
    const model=hero==="watcher"?combined[hero]:models[hero];
    const change=hero==="watcher"?{heart:spec.budget}:{city:{...model.search.city,...spec.budget}};
    horizon[hero]={...model,...spec,search:{...model.search,...change}};
  }
  supplies={};
  for(const [hero,spec] of Object.entries(supplyTrial)){
    const model=horizon[hero];
    supplies[hero]={...model,...spec,search:{...model.search,...spec.settings}};
  }
  previous=prior;
  archive=older;
  latest=history.find(entry=>entry.status==="live");
  el("winLink").hidden=!wins;
  el("winLink").onclick=()=>el("versions").close();
  el("openVersions").hidden=false;
  el("openVersions").onclick=showVersions;
  el("versions").onclose=()=>{
    if(["#versions","#double","#v1.10","#v1.11"].includes(location.hash))window.history.replaceState(null,"","#home");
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
  if(supplies?.watcher){
    const link=node("a",null,"experimentLink");
    link.href="#v1.11";
    link.append(node("strong",supplies.watcher.version),node("span","検証版　ウォッチャーのデッキとHP温存"),node("b","結果を見る →"));
    button.after(link);
  }
}
export function describeModel(label,hero){
  if(!current)return;
  label.textContent=hero==="all"?"キャラ別モデル":current[hero].family+" "+current[hero].version;
}
