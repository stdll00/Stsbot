import {showPowerCases} from "./power.mjs?v=10";

// Standard runs use models. A trial can only be launched in the comparison view.
const statuses={live:"公開中",research:"検証中",past:"旧版"};
const el=id=>document.getElementById(id);
const number=new Intl.NumberFormat("ja-JP",{maximumFractionDigits:4});
let current,previous,archive,latest,trials,doubles,combined,horizon,supplies,decks,bosses,power,stance,wins;

export const isVersion=v=>typeof v==="string"&&/^v\d+(?:\.\d+){1,3}$/.test(v);
function release(hero,old){
  if(!old||old===current?.[hero]?.version)return current?.[hero];
  if(old===trials?.[hero]?.version)return trials[hero];
  if(old===doubles?.[hero]?.version)return doubles[hero];
  if(old===combined?.[hero]?.version)return combined[hero];
  if(old===horizon?.[hero]?.version)return horizon[hero];
  if(old===supplies?.[hero]?.version)return supplies[hero];
  if(old===decks?.[hero]?.version)return decks[hero];
  if(old===bosses?.[hero]?.version)return bosses[hero];
  if(old===power?.[hero]?.version)return power[hero];
  if(old===stance?.[hero]?.version)return stance[hero];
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
  add(trials?.[hero],hero==="silent"?previous[hero].version:active,"trial","検証版",hero==="silent"?trials?.[hero]?.version:active);
  add(doubles?.[hero],active,"double","連戦");
  add(combined?.[hero],doubles?.[hero]?.version,"combined","連戦＋終盤");
  const test=horizon?.[hero];
  add(test,test?.from,"horizon",hero==="watcher"?"心臓戦":"33階");
  add(supplies?.[hero],test?.version,"supplies","デッキとHP温存");
  add(decks?.[hero],test?.version,"deck","デッキのみ","v1.12-deck");
  add(decks?.[hero],supplies?.[hero]?.version,"balance","矛と盾");
  add(bosses?.[hero],decks?.[hero]?.version,"retrained","連戦の追加学習");
  add(power?.[hero],power?.[hero]?.from,"power","デッキパワー");
  add(stance?.[hero],stance?.[hero]?.from,"stance","循環の準備");
  return choices;
}
export const modelVersion=(hero,old=false)=>release(hero,old)?.version??"";
export const modelHash=(hero,old=false)=>release(hero,old)?.sha256??"";
export const modelSearch=(hero,old=false)=>release(hero,old)?.search;
export const exampleSeed=hero=>current?.[hero]?.example??"";
export const examples=hero=>[...current?.[hero]?.examples??[],...trials?.[hero]?.examples??[],...doubles?.[hero]?.examples??[],...combined?.[hero]?.examples??[],...horizon?.[hero]?.examples??[],...supplies?.[hero]?.examples??[],...decks?.[hero]?.examples??[],...bosses?.[hero]?.examples??[],...power?.[hero]?.examples??[],...stance?.[hero]?.examples??[]];
export const versionStatus=(hero,v)=>v&&[trials,doubles,combined,horizon,supplies,decks,bosses,power,stance].some(set=>set?.[hero]?.version===v)?"検証版":v===modelVersion(hero)?"公開中":"旧版";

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
  const family=model.family+(model.search?.assist?" + 呪い対策・終盤の先読み":model.search?.protection?" + 鍵・生存判断":model.search?.act3?" + 第2〜4幕の先読み":model.search?.city?" + 第2幕の先読み":"");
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
  const archived=model?.examples?.find(item=>(item.to??model.version)===entry.version);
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
function makeGroup(labels,description,onSelect,className){
  const group=node("div",null,className);
  group.setAttribute("role","group");
  group.setAttribute("aria-label",description);
  labels.forEach((label,i)=>{
    const button=node("button",label);
    button.type="button";
    button.onclick=()=>{
      for(const b of group.children)b.setAttribute("aria-pressed",String(b===button));
      onSelect(i);
    };
    group.append(button);
  });
  return group;
}

function tableOf(versions,rows){
  const table=node("table");
  const header=node("tr");
  for(const name of ["指標",...versions]){
    const th=node("th",name);
    th.scope="col";
    header.append(th);
  }
  table.append(header);
  for(const [key,values] of rows){
    const line=node("tr"),head=node("th",key);
    head.scope="row";
    line.append(head,...values.map(value=>node("td",value)));
    table.append(line);
  }
  return table;
}

function routeLinks(spec,path){
  const replays=node("div",null,"supplyReplays");
  replays.append(node("b","判断が変わった場面を見る"));
  for(const e of spec.examples){
    const link=node("a",e.label);
    link.href="#compare/"+(e.id??e.seed);
    link.onclick=()=>el("versions").close();
    replays.append(link);
  }
  const source=node("a","評価方法と全ランの記録 ↗","benchMethod");
  source.href="https://github.com/stdll00/Stsbot/tree/master/experiments/"+path;
  source.target="_blank";
  source.rel="noopener";
  return [replays,source];
}

const signed=n=>(n>0?"+":"")+n.toFixed(2);
const intervalText=interval=>interval.map(signed).join("〜");
const counts=xs=>xs.map(n=>number.format(n)+"回");
function deckStats(stats,data){
  const {order,totals,vs_base:base,vs_previous:prev}=data;
  const summary=node("p","ネオーから"+number.format(data.starts)+"シード。第4幕に進んだ"+prev.starts+"件について、心臓未到達はHPを0として平均しました。");
  const table=tableOf(order,[
    ["平均HP",totals.map(([n,,hp])=>(hp/n).toFixed(1))],
    ["心臓到達",counts(totals.map(row=>row[1]))],
    ["持込合計",totals.map(row=>row[3]+"本")],
    ["心臓撃破",counts(totals.map(row=>row[4]))]
  ]);
  const detail=node("div",null,"routeDetails");
  const tabs=makeGroup(["v1.11 との差","v1.10 との差"],"比較対象",i=>{
    const c=i?base:prev;
    const change=(c.hp[1]-c.hp[0])/c.starts;
    detail.replaceChildren(
      node("b",i?"休憩所と店の判断だけを変更":"55階の戦い方だけを変更"),
      node("p","v1.12 の平均HPの差は "+signed(change)+"（95%区間 "+intervalText(c.interval)+"）。HPが増えたランは"+c.gained+"件、減ったランは"+c.lost+"件です。")
    );
  },"benchSets compareSets");
  stats.replaceChildren(summary,table,node("small","持込合計は心臓戦に残せたポーションの本数です。"),tabs,detail);
  tabs.firstElementChild.click();
}

function bossStats(stats,data,spec){
  const {entrances,floors,interval}=data;
  const [old,now,gained,lost]=floors["55"];
  const lead=node("p","ネオーから"+number.format(data.starts)+"シード。50階まで進んだ"+entrances+"件で、同じデッキ・HPから比較しました。");
  const comparison=node("div",null,"routeRate");
  comparison.append(node("b","50階から矛と盾まで進んだ割合"));
  for(const [i,total] of [old,now].entries()){
    const line=node("div"),track=node("span"),fill=node("i");
    const percent=100*total/entrances;
    fill.style.width=percent+"%";
    track.append(fill);
    line.append(node("small",i?spec.version:spec.from),track,node("strong",percent.toFixed(1)+"%"));
    comparison.append(line);
  }
  const delta=node("p","新たに到達 "+gained+"件、到達を逃したラン "+lost+"件。差は "+signed(100*(now-old)/entrances)+" ポイント（95%区間 "+intervalText(interval)+"）。");
  const table=tableOf([spec.from,spec.version],[
    ["矛と盾に到達",counts([old,now])],
    ["2体目のボスへ",counts(floors["51"].slice(0,2))],
    ["心臓に到達",counts(floors["56"].slice(0,2))],
    ["心臓撃破",counts(floors["57"].slice(0,2))],
    ["心臓戦の平均HP",data.hp.map(n=>(n/entrances).toFixed(2))]
  ]);
  const note=node("small","平均HPは50階からの全"+entrances+"件が対象です。心臓未到達は0で数えます。");
  const more=node("details");
  more.append(node("summary","両版で心臓に届いた時のHPと勝敗"));
  const {count,hp,increased,decreased,wins}=data.common;
  if(count){
    const means=hp.map(n=>(n/count).toFixed(1)).join(" → ");
    more.append(
      node("p","両版とも心臓に届いた"+count+"件の平均開始HPは "+means+"。HPが増えたのは"+increased+"件、減ったのは"+decreased+"件です。"),
      node("p","この"+count+"件の心臓撃破は "+wins.join(" → ")+"件でした。")
    );
  }
  for(const [floor,text] of [[51,"2体目のボスに到達"],[56,"心臓に到達"],[57,"心臓を撃破"]]){
    const [,,,missed]=floors[floor];
    more.append(node("p",text+"できたのは、v1.13 だけで"+floors[floor][2]+"件、v1.12 だけで"+missed+"件です。"));
  }
  stats.replaceChildren(lead,comparison,delta,table,note,more);
}

function heartBreakdown(hero,{history,fresh,rematch},prior){
  const watcher=hero==="watcher";
  const box=node("details",null,"powerEvidence supplyStats");
  const ready=watcher?"循環候補":"残像2枚以上";
  const active=watcher?"HPを保ち2周以上":"残像を2重発動";
  const diff=(a,b)=>a.map((n,i)=>n-b[i]);
  const record=([n,w])=>n?`${w} / ${n}`:"該当なし";
  const row=(label,select)=>[label,[history,fresh].map(data=>record(select(data)))];
  box.append(node("summary","同じデッキで再戦した結果と開始HP別の成績"),
    node("p",`過去の${rematch.starts}戦すべてで開始時のデッキとHPをそろえ、心臓戦だけを再計算しました。${rematch.changed}戦で手順が変わりました。`),
    tableOf([prior,"v1.14"],[
      ["心臓撃破",counts(rematch.wins.slice(0,2))],
      [active,counts(rematch.active.map(([n])=>n))],
      ["そのうち撃破",counts(rematch.active.map(([,w])=>w))]
    ]),
    node("p","次の表は元の記録と新規の通し評価を条件ごとに集計しています。撃破数 / 該当する戦闘数で、同じ戦闘が複数の行に入ります。"),
    tableOf(["過去の記録","新規 v1.14"],[
      row("心臓戦すべて",r=>r.all),
      row(ready,r=>r.ready),
      row(active,r=>r.active),
      row("HP50以上・候補あり",r=>r.hp50Ready),
      row("HP50以上・候補なし",r=>diff(r.hp50,r.hp50Ready)),
      row("HP50未満・候補あり",r=>diff(r.ready,r.hp50Ready)),
      row("HP50未満・候補なし",r=>diff(diff(r.all,r.hp50),diff(r.ready,r.hp50Ready)))
    ]),
    node("p",watcher?
      "候補は猪突猛進があり、平静と憤怒を往復する費用を回収できる構成です。枚数は問いません。2周の判定には各周でHPとエナジーを維持し、実際にダメージを与える必要があります。":
      "候補は強化前・強化済みを合わせて残像を2枚以上持つ構成です。発動数には戦闘中に追加された効果も含みます。"),
    node("small","過去の記録は実例の選出元にある旧版の心臓戦です。新規は下の通し評価で v1.14 が到達した戦闘です。開始HPで分けても、他のカードやレリックなどの影響が残ります。"));
  return box;
}

function powerBench(panel,trial,jp){
  let currentHero;
  const section=node("div");
  const cases=fetch("./power-cases.json"+new URL(import.meta.url).search)
    .then(r=>r.ok?r.json():null).catch(()=>null);
  const heroes=makeGroup(["ウォッチャー","サイレント"],"デッキパワーを比較するキャラクター",i=>{
    const hero=currentHero=i?"silent":"watcher";
    const spec=trial[hero],report=spec.report;
    const title=node("h3",i?"残像はどこまで防げる？":"同じHP68から、ループを比較");
    const description=node("p",i?"デッキ内の枚数と、実際に発動した残像の数を分けて追います。":"平静と憤怒を行き来し、手札とエナジーが戻るか、HPを失わず心臓を削れるかを調べます。");
    const host=node("div","実戦記録を読み込み中…","powerCases");
    cases.then(data=>{
      if(hero!==currentHero)return;
      if(data)showPowerCases(host,data,hero,jp,spec.from);
      else host.textContent="実戦記録を取得できませんでした。";
    });
    const disclaimer=node("p","保存したデッキから心臓戦だけを v1.14 で再計算した実例です。下の通し成績には加えていません。","powerCaption");
    const stats=node("div",null,"supplyStats");
    stats.setAttribute("aria-live","polite");
    const sets=makeGroup(["新規合計","1組目","2組目","固定"],"評価したシード",j=>{
      const data=[report.combined,...report.draws,report.fixed][j];
      const count=node("p",`ネオーから${number.format(data.starts)}件。選択が変わったのは${data.changed}件です。`);
      const rows=[[34,"第3幕"],[50,"ボス連戦"],[55,"矛と盾"],[56,"心臓到達"],[57,"心臓撃破"]];
      const table=tableOf([spec.from,spec.version],rows.map(([f,label])=>[label,counts(data.floors[f].slice(0,2))]));
      const note=node("small",j===3?"以前のシードを再利用した参考値です。新規合計に含めていません。":"学習と候補選びに使わなかった評価用シードです。");
      const more=node("details");
      more.append(node("summary","勝敗や到達の入れ替わり"));
      for(const [f,label] of rows){
        const [,,gain,loss]=data.floors[f];
        more.append(node("p",`${label}　新たに達成 ${gain}件・達成を逃したラン ${loss}件`));
      }
      stats.replaceChildren(count,table,note,more);
      if(spec.broad&&j===0){
        const first=spec.broad.combined;
        const detail=node("details");
        detail.append(node("summary","組み合わせが未完成でも優先した場合"),
          node("p",`初期案は別の${number.format(first.starts)}シードで検証しました。心臓到達は増えましたが、ボス連戦まで進めたランが減ったため、採用を見送りました。`),
          tableOf([spec.from,"初期案"],rows.map(([f,label])=>[label,counts(first.floors[f].slice(0,2))])));
        stats.append(detail);
      }
    },"benchSets powerSets");
    const rule=node("p",i?
      "残像の2枚目や、手札交換に反射や策士を組み合わせられる選択を優先します。":
      "16枚以下で、猪突猛進のドローと平静解除のエナジー回収がかみ合う選択を優先します。コストが変動するスネッコアイ所持時は除きます。");
    section.replaceChildren(title,description,host,disclaimer,heartBreakdown(hero,spec.evidence,spec.from),node("h3","デッキ構築を変えた通し成績"),rule,sets,stats,...routeLinks(spec,"power-v1.14"));
    sets.firstElementChild.click();
  },"benchSets powerHeroes");
  panel.replaceChildren(node("small","デッキパワー　v1.14 検証版","supplyTag"),heroes,section);
  heroes.firstElementChild.click();
}

function stanceBench(panel,spec){
  const {combined,draws,development,cycles}=spec.report;
  const title=node("h3","猪突猛進を先に取るとどうなる？");
  const story=node("p","平静と憤怒の往復が、噴火の強化などで実現できそうな時から準備します。戦闘の判断は v1.14 と共通です。");
  const stats=node("div",null,"supplyStats stanceStats");
  stats.setAttribute("aria-live","polite");
  const sets=makeGroup(["新規合計","1組目","2組目","固定"],"循環の準備を調べるシード",i=>{
    const data=[combined,...draws,development.setup][i];
    const {build,floors}=data;
    const tally=node("p",`${number.format(data.starts)}ランのうち、手順が変わったのは${data.changed}件です。`);
    const cards=node("div",null,"stanceCards");
    const phases=[["第3幕で循環候補",build.balanced],["心臓到達",floors[56]],["心臓撃破",floors[57]]];
    for(const [label,[a,b]] of phases){
      const item=node("div");
      item.append(node("small",label),node("strong",`${a} → ${b}`));
      cards.append(item);
    }
    const setup=[["猪突猛進を報酬・店で取得",build.tookRush],["第3幕入口で所持",build.rush],
      ["同・循環候補",build.balanced],["同・防御手段も所持",build.defense],
      ["50階で循環候補",build.engine50],["56階で循環候補",build.engine56]];
    const route=[["第3幕",floors[34]],["ボス連戦",floors[50]],["矛と盾",floors[55]],["心臓到達",floors[56]],["心臓撃破",floors[57]]];
    const body=node("div");
    const view=makeGroup(["デッキ構築","到達と撃破"],"比較する指標",j=>{
      const rows=j?route:setup;
      const table=tableOf([spec.from,spec.version],rows.map(([label,values])=>[label,counts(values.slice(0,2))]));
      const shifts=node("details");
      shifts.append(node("summary","同じシードでの入れ替わり"),
        tableOf(["新版のみ","旧版のみ"],rows.map(([label,values])=>[label,counts(values.slice(2))])));
      const note=node("small",j?"ネオーから開始し、途中で敗れたランも集計に含めています。":
        "猪突猛進のドローと、平静解除によるエナジー回収で往復できる構成を循環候補とします。敵の攻撃が必要な場合も含みます。防御は精神要塞か拒絶の手の所持を数えます。");
      body.replaceChildren(table,note,shifts);
    },"benchSets stanceView");
    stats.replaceChildren(tally,cards,view,body);
    if(i===0){
      const [before,after]=cycles;
        const [old,now]=spec.report.bossReview;
        const review=node("details",null,"stanceReview");
        const pair=label=>counts([old[label],now[label]]);
        review.append(node("summary","50階で循環候補だったデッキの戦闘結果"),
          tableOf([spec.from,spec.version],[["候補の数",pair("candidates")],
            ["デッキ枚数",[old,now].map(v=>v.size.join("〜"))],
            ["猪突猛進を発動",pair("active")],["同じ手順で2周",pair("repeated")],
            ["50階で敗退",pair("lost50")],["51階で敗退",pair("lost51")]]),
          node("small","50〜51階の戦闘を再生し、同じターン内で手札と構えが元に戻り、HPとエナジーを保ちながら敵のHPを減らす手順を2回続けたか調べました。"));
        review.append(node("small",`新版では猪突猛進の発動後、平静札と憤怒札が同時に手札にあったのは${now.paired}件。平静から噴火かかんしゃくを使った${now.exits}件では、その直前に山札と捨て札が合計で最低でも${now.outside[0]}枚残っていました。`));
        stats.append(review);
      stats.append(node("p",`心臓戦でHPとエナジーを維持し、ダメージを与えながら2周以上できたのは、旧版${before[0]}戦、新版${after[0]}戦でした。`));
    }
    if(i===3)stats.append(node("small","方針を選ぶために使った固定シードです。新規合計には含めていません。"));
    view.firstElementChild.click();
  },"benchSets stanceSets");
  const select=node("details",null,"supplyStats stanceArms");
  select.append(node("summary","固定シードの3案と追加検証"),
    tableOf(["循環候補","ボス連戦","矛と盾"],[["v1.14",development.setup,0],["早めに準備",development.setup,1],
      ["見送り・削除",development.trim,1],["両方を併用",development.both,1]].map(([label,r,i])=>[
        label,counts([r.build.balanced[i],r.floors[50][i],r.floors[55][i]])])),
    node("small","循環候補は第3幕入口で集計。早めに準備する案はボス連戦と矛と盾への到達数を維持しつつ、候補が最も増えたため、新規2組で試しました。"));
  const extra=spec.followup.combined;
  select.append(node("h4","別の抽選で精神要塞の優先条件を検証"),
    node("small",`猪突猛進を持っている時だけ精神要塞の優先度を上げる案を試しました。新規${number.format(extra.starts)}件で v1.15 と手順が変わったのは${extra.changed}件です。`),
    tableOf([spec.from,spec.version,"条件付き"],[
      ["第3幕",counts(extra.floors[34])],["循環候補",counts(extra.build.balanced)],
      ["ボス連戦",counts(extra.floors[50])],["矛と盾",counts(extra.floors[55])],
      ["心臓到達",counts(extra.floors[56])],["心臓撃破",counts(extra.floors[57])]]),
    node("small","条件を加えても心臓到達と撃破に変化はなく、v1.15の判断を維持しました。"));
  panel.replaceChildren(node("small","ウォッチャー　v1.15 検証版","supplyTag"),title,story,sets,stats,select,...routeLinks(spec,"stance-v1.15"));
  sets.firstElementChild.click();
}

function setupRoutes(deck,boss,trial,early,jp){
  if(!deck?.report||!boss?.report)return;
  const panel=el("routeBench"),supply=el("supplyBench");
  const labels=["v1.15 循環の準備","v1.14 デッキパワー","v1.13 連戦","v1.12 デッキ","v1.11 温存"];
  const tabs=makeGroup(labels,"検証するモデル",i=>{
    const dialog=el("versions");
    if(dialog.open){
      const hash="#"+tabs.children[i].dataset.route;
      if(location.hash!==hash)window.history.replaceState(null,"",hash);
      dialog.dataset.route=hash;
    }
    const bench=el("powerBench"),first=el("stanceBench");
    first.hidden=i!==0;
    bench.hidden=i!==1;
    panel.hidden=i!==2&&i!==3;
    supply.hidden=i!==4;
    if(!i){
      if(!first.childElementCount)stanceBench(first,early);
      return;
    }
    if(i===1){
      if(!bench.childElementCount)powerBench(bench,trial,jp);
      return;
    }
    if(i===4){
      supply.querySelector("button").click();
      return;
    }
    const isDeck=i===3;
    const spec=isDeck?deck:boss;
    const title=node("h3",isDeck?"デッキ構築とHP温存の効果":"ボス2連戦を追加学習");
    const badge=node("small","ウォッチャー　"+spec.version+" 検証版","supplyTag");
    const lead=node("p",isDeck?"v1.10 に休憩所と店の先読みを加えたのが v1.12 です。v1.11 と比べると、矛と盾でのHPとポーションの評価だけが変わります。":
      "50・51階で、どの手が連戦突破につながるかを予測するモデルを更新。休憩所や店、心臓戦の判断は v1.12 と共通です。");
    const stats=node("div",null,"supplyStats");
    stats.setAttribute("aria-live","polite");
    const group=makeGroup(["新規合計","1組目","2組目"],"新規シードの集計範囲",j=>{
      const data=j?spec.report.draws[j-1]:spec.report.combined;
      if(isDeck)deckStats(stats,data);
      else bossStats(stats,data,spec);
    },"benchSets routeSets");
    panel.replaceChildren(badge,title,lead,group,stats,...routeLinks(spec,isDeck?"deck-v1.12":"boss-v1.13"));
    group.firstElementChild.click();
  },"benchSets routeTabs");
  tabs.id="routeTabs";
  for(const [i,btn] of Array.from(tabs.children).entries())btn.dataset.route=[early.version,"v1.14",boss.version,deck.version,"v1.11"][i];
  el("stanceBench").before(tabs);
  tabs.children[0].click();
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
    const table=tableOf([spec.from,spec.version],[
      ["平均HP",hp.map(n=>(n/starts).toFixed(1))],
      ["心臓戦到達",counts(arrivals)],
      ["ポーション残数",potions.map(n=>n+"本")],
      ["心臓撃破",counts(wins)]
    ]);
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
  root.replaceChildren(badge,title,lead,options,stats,...routeLinks(spec,"supplies-v1.11"));
  select(0);
}

export function showVersions(){
  const dialog=el("versions");
  if(!current)return;
  if(!dialog.open)dialog.showModal();
  dialog.dataset.route=location.hash;
  dialog.querySelector(".versionsBody").scrollTop=0;
  const route=Array.from(dialog.querySelectorAll("[data-route]")).find(b=>"#"+b.dataset.route===location.hash);
  if(!route&&location.hash==="#versions"){
    dialog.querySelector('[data-route="v1.15"]')?.click();
    window.history.replaceState(null,"","#versions");
    dialog.dataset.route="#versions";
  }
  if(route){
    route.click();
    route.focus({preventScroll:true});
    el("routeTabs").scrollIntoView({block:"start"});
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
export function setupVersions({models,history,previous:prior,archive:older,revision,benchmark:measurements,comparisons,seedAudit,endgameAudit,doubleAudit,searchAudit,trial={},doubleBoss={},combinedTrial={},searchTrial={},supplyTrial={},deckTrial={},bossTrial={},powerTrial={},stanceTrial={},victories},heroes,jp){
  if(!Object.keys(heroes).every(k=>isVersion(models[k]?.version))||!history.length)return;
  el("publishedModels").replaceChildren(...Object.entries(heroes).map(([k,label])=>checkpoint(k,label,models[k])));
  supplyBench(supplyTrial.watcher);
  setupRoutes(deckTrial.watcher,bossTrial.watcher,powerTrial,stanceTrial.watcher,jp);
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
    const model=hero==="silent"?prior[hero]:models[hero];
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
    const model=hero==="watcher"?combined[hero]:hero==="silent"?prior[hero]:models[hero];
    const change=hero==="watcher"?{heart:spec.budget}:{city:{...model.search.city,...spec.budget}};
    horizon[hero]={...model,...spec,search:{...model.search,...change}};
  }
  supplies={};
  for(const [hero,spec] of Object.entries(supplyTrial)){
    const model=horizon[hero];
    supplies[hero]={...model,...spec,search:{...model.search,...spec.settings}};
  }
  decks={};
  for(const [hero,spec] of Object.entries(deckTrial)){
    const model=horizon[hero];
    decks[hero]={...model,...spec,search:{...model.search,supplies:supplies[hero].search.supplies}};
  }
  bosses={};
  for(const [hero,spec] of Object.entries(bossTrial)){
    const model=decks[hero];
    bosses[hero]={...model,...spec,search:{...model.search,double:{...model.search.double,...spec.weights}}};
  }
  power={};
  for(const [hero,spec] of Object.entries(powerTrial)){
    const model=hero==="watcher"?bosses[hero]:horizon[hero];
    power[hero]={...model,...spec,search:{...model.search,deckPower:true}};
  }
  stance={};
  for(const [hero,spec] of Object.entries(stanceTrial)){
    const model=power[hero];
    stance[hero]={...model,...spec,search:{...model.search,stancePlan:spec.mode}};
  }
  previous=prior;
  archive=older;
  latest=history.find(entry=>entry.status==="live");
  el("winLink").hidden=!wins;
  el("winLink").onclick=()=>el("versions").close();
  el("openVersions").hidden=false;
  el("openVersions").onclick=showVersions;
  el("versions").onclose=()=>{
    const dialog=el("versions");
    if(dialog.open||location.hash!==dialog.dataset.route)return;
    if(["#versions","#double","#v1.10","#v1.11","#v1.12","#v1.13","#v1.14","#v1.15"].includes(location.hash))window.history.replaceState(null,"","#home");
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
  if(stance?.watcher){
    const link=node("a",null,"experimentLink");
    link.href="#v1.15";
    link.append(node("strong",stance.watcher.version),node("span","ウォッチャー　循環を見越したデッキ構築"),node("b","結果を見る →"));
    button.after(link);
  }
}
export function describeModel(label,hero){
  if(!current)return;
  label.textContent=hero==="all"?"キャラ別モデル":current[hero].family+" "+current[hero].version;
}
