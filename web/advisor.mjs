import {evaluate} from "./inference.mjs";
import {mountHome,heroes} from "./stats.mjs?v=10";
import {mountDemo,combatLabel} from "./demo.mjs?v=10";
import {setupVersions,modelVersion,showVersions} from "./versions.mjs?v=10";

const $ = id => document.getElementById(id);
const svg = id => `<svg aria-hidden="true"><use href="./icons.svg#${id}"/></svg>`;
const titles = {neow:"ネオーのボーナス、どれを選ぶ？",card:"この報酬、デッキに入れる？",boss:"ボスレリック、どれを取る？",upgrade:"どのカードを強化する？",remove:"どのカードを削除する？"};
titles.home="AIの戦績";
titles.demo="ランデモ";
let disposeDemo;
const gifts = {
  THREE_CARDS:["カード3枚から1枚選ぶ","最初の戦闘前に攻撃札を増やせます。欲しいカードがなければ見送れます。"],
  ONE_RANDOM_RARE_CARD:["ランダムなレアカード1枚","カードを選べません。高コストのカードを引いたときの序盤の動きに注意。"],
  REMOVE_CARD:["カードを1枚削除","デッキが小さくなり、欲しいカードを引く頻度が上がります。"],
  UPGRADE_CARD:["カードを1枚強化","最初の休憩所を待たずに強化できます。次に「強化」で候補を比較できます。"],
  RANDOM_COLORLESS:["無色カードを選ぶ","攻撃と防御のどちらが足りないか、直近の戦闘を考えて選びましょう。"],
  TRANSFORM_CARD:["カードを1枚変化","初期カードを入れ替えます。変化先は選べないので、結果を見てから報酬を選びましょう。"],
  THREE_SMALL_POTIONS:["ポーション3個","空き枠を確認し、序盤のエリート戦に残すものを選びましょう。"],
  RANDOM_COMMON_RELIC:["ランダムなコモンレリック","デッキの枚数を増やさずに効果を得られます。入手後にレリック欄へ追加できます。"],
  TEN_PERCENT_HP_BONUS:["最大HPを7増やす","HPに余裕ができるため、序盤のエリートに挑みたいときの選択肢です。"],
  HUNDRED_GOLD:["100ゴールドを得る","序盤に店を通れるか確認しましょう。店まで戦力は上がりません。"],
  THREE_ENEMY_KILL:["ネオーの哀歌（敵のHPを1に）","3戦以内にエリートへ届くルートがあれば特に有効です。実際のマップは推論に含みません。"],
  RANDOM_COLORLESS_2:["無色レアカードを選ぶ","代償を先に払います。提示されるカードはランダムです。"],
  REMOVE_TWO:["カードを2枚削除","初期カードを減らせます。削除後に攻撃と防御のどちらが不足するか確認しましょう。"],
  TRANSFORM_TWO_CARDS:["カードを2枚変化","デッキの枚数を保ちながら初期カードを2枚入れ替えます。変化先はランダムです。"],
  ONE_RARE_RELIC:["ランダムなレアレリック","レリックの種類は選べません。代償を払った後に最初のエリートを避けられるか確認しましょう。"],
  THREE_RARE_CARDS:["レアカード3枚から1枚選ぶ","序盤から使えるカードを選べます。残りのエナジーで防御できるかにも注目しましょう。"],
  TWO_FIFTY_GOLD:["250ゴールドを得る","最寄りの店までの戦闘数を確認してください。買い物をするまで代償だけが残ります。"],
  TWENTY_PERCENT_HP_BONUS:["最大HPを14増やす","長期的にHPに余裕ができます。受ける代償も含めて選びましょう。"],
  BOSS_RELIC:["初期レリックをボスレリックと交換","バーニングブラッドを失います。戦闘後の回復を前提にしたルートに注意しましょう。"]
};
const costs={NONE:"代償なし",CURSE:"呪いを1枚受け取る",NO_GOLD:"所持金をすべて失う",PERCENT_DAMAGE:"18ダメージを受ける",TEN_PERCENT_HP_LOSS:"最大HPを7失う"};
const bosses = {1:{55:"スライムボス",35:"ヘクサゴースト",63:"ガーディアン"},2:{13:"ブロンズ・オートマトン",18:"チャンプ",21:"コレクター"},3:{14:"目覚めし者",26:"デカ＆ドヌー",66:"タイムイーター"}};
const starter = {hp:68,max_hp:75,gold:99,energy_master:3,deck:{"Strike_R":5,Defend_R:4,Bash:1,AscendersBane:1},relics:["Burning Blood"],boss:55,floor:1,room_kind:1};
const fresh = ()=>structuredClone(starter);
const memory = "stsbot.run.v1";
let run=fresh(), kind, vocab, names, trials, ort, session, loadTask, bankTask, version=0;
let bonuses=["REMOVE_CARD","HUNDRED_GOLD","TRANSFORM_TWO_CARDS","BOSS_RELIC"], cost="TEN_PERCENT_HP_LOSS", openingBoss=55, short=false;
let rewards=["Shrug It Off","Headbutt","Inflame"], relicChoices=["Coffee Dripper","Snecko Eye","Runic Pyramid"];
const total = deck => Object.values(deck).reduce((a,b)=>a+b,0);
const actOf = floor => floor<=17 ? 1 : floor<=34 ? 2 : 3;
const byName = (a,b)=>jp(a).localeCompare(jp(b),"ja");
const jp = id => id.endsWith("+") ? jp(id.slice(0,-1))+"+" : names[id] ?? id;
const label = id => gifts[id.split("/")[0]]?.[0] ?? jp(id);
const options = (source,value)=>Object.entries(source).map(([id,name])=>`<option value="${id}" ${String(value)===id?"selected":""}>${name}</option>`).join("");
const select = (id,source,value,title)=>`<select aria-label="${title}" id="${id}">${options(source,value)}</select>`;
const number = (id,title,min,max)=>`<label>${title}<input type="number" inputmode="numeric" id="${id}" min="${min}" max="${max}" value="${run[id]}"></label>`;
const sum = (a,b)=>a+b;

async function fetchFile(path,json=true){
  const url=new URL("./"+path,import.meta.url);
  url.search=new URL(import.meta.url).search||url.search;
  const res=await fetch(url);
  if(!res.ok) throw Error(path);
  return json ? res.json() : res.arrayBuffer();
}
function notice(message=""){
  $("error").hidden=!message;
  $("error").textContent=message;
}
async function load(){
  ort=await import("./ort.wasm.min.mjs");
  ort.env.wasm.numThreads=1;
  session=await ort.InferenceSession.create(await fetchFile("ironclad-v2.onnx",false),{executionProviders:["wasm"]});
  return {ort,session,tie:vocab.tie};
}
function loadIron(){
  return loadTask??=load().catch(error=>{loadTask=null;throw error});
}
function loadBank(){
  return bankTask??=fetchFile("vectors.bin",false).then(b=>new Float32Array(b)).catch(error=>{bankTask=null;throw error});
}

function choices(){
  if(kind==="neow") return short ? ["TEN_PERCENT_HP_BONUS/NONE","THREE_ENEMY_KILL/NONE"] : bonuses.map((name,i)=>name+"/"+(i===2?cost:"NONE"));
  if(kind==="card") return rewards;
  if(kind==="boss") return relicChoices;
  return Object.keys(vocab.cards).filter(c=>run.deck[c] && (kind==="upgrade" ? !!vocab.cards[c+"+"] : !["AscendersBane","CurseOfTheBell","Necronomicurse"].includes(c)));
}
function state(){
  const input=kind==="neow" ? {...fresh(),boss:openingBoss,floor:0,room_kind:0} : {...run};
  input.act=actOf(input.floor);
  if(kind==="boss"){
    input.act=Math.min(2,input.act);
    input.floor=input.act*17;
    input.room_kind=5;
    if(!bosses[input.act][input.boss]) input.boss=+Object.keys(bosses[input.act])[0];
  }
  if(kind==="upgrade") input.room_kind=3;
  if(kind==="remove") input.room_kind=4;
  return {...input,kind,choices:choices()};
}
function validate(r){
  for(const [key,max] of Object.entries({floor:51,gold:9999,hp:999,max_hp:999,energy_master:9})){
    if(!Number.isInteger(r[key]) || r[key]<(key==="gold"?0:1) || r[key]>max) throw Error("階数・HP・所持金・エナジーを確認してください。");
  }
  if(r.hp>r.max_hp) throw Error("現在HPは最大HP以下にしてください。");
  if(!Object.hasOwn(bosses[actOf(r.floor)],r.boss) || ![1,2,7].includes(r.room_kind)) throw Error("階数とボスを確認してください。");
  if(!Array.isArray(r.relics) || r.relics.some(x=>typeof x!=="string"||!Object.hasOwn(vocab.relics,x))) throw Error("未対応のレリックがあります。");
  if(!total(r.deck) || total(r.deck)>100 || Object.entries(r.deck).some(([k,n])=>!Object.hasOwn(vocab.cards,k)||!Number.isInteger(n)||n<1||n>10)) throw Error("デッキは1〜100枚、同じカードは強化別で10枚までです。");
}
function update(fn){
  try{
    const next=structuredClone(run);
    fn(next);
    validate(next);
    run=next;
    try{localStorage.setItem(memory,JSON.stringify(run))}catch{}
    notice();
    render();
  }catch(e){notice(e.message)}
}

function neowForm(){
  const slotNames=["カード","恩恵","代償つき","交換"];
  const icons=["hammer","flare","blade","shield"];
  return `<div class="panel">
    <div class="line"><h2>提示された選択肢</h2><div class="switch"><button id="four" aria-pressed="${!short}">4択</button><button id="two" aria-pressed="${short}">2択</button></div></div>
    <p>初期表示は入力例です。ゲームと同じ内容にすると、その場で再計算します。</p>
    <div class="offers">${(short?choices().map(x=>x.split("/")[0]):bonuses).map((name,i)=>{
      const items=Object.fromEntries(Object.entries(gifts).filter(([k])=>vocab.neow[Object.keys(vocab.neow).find(key=>key.startsWith(k+"/"))].slot===i).map(([k,[text]])=>[k,text]));
      const penalty=Object.fromEntries(Object.entries(costs).filter(([c])=>vocab.neow[name+"/"+c]));
      return `<div class="offer"><div class="art">${svg(icons[i])}</div><div><small>0${i+1}　${short?"":slotNames[i]}</small>
        ${short||i===3 ? `<strong>${gifts[name][0]}</strong>` : select("slot"+i,items,name,slotNames[i])}
        ${i===2 ? select("cost",penalty,cost,"代償"):""}</div></div>`;
    }).join("")}</div>
    <label class="boss">Act 1 のボス ${select("openingBoss",bosses[1],openingBoss,"Act 1 のボス")}</label>
  </div>`;
}

function pick(title,list,choose){
  $("pickerTitle").textContent=title;
  const search=$("query");
  search.value="";
  const normalize=t=>t.toLowerCase().replace(/[ぁ-ゖ]/g,c=>String.fromCharCode(c.charCodeAt(0)+96)).replaceAll(" ","");
  function fill(){
    const ids=list.filter(x=>normalize(jp(x)+x).includes(normalize(search.value)));
    $("choices").innerHTML=ids.map(x=>`<button><b>${jp(x)}</b><small>${x}</small></button>`).join("") || "<p>該当なし</p>";
    $("choices").querySelectorAll("button").forEach((button,i)=>button.onclick=()=>{
      $("picker").close();
      choose(ids[i]);
    });
  }
  search.oninput=fill;
  fill();
  $("picker").showModal();
  search.focus();
}
const buttons = (id,title)=>`<button id="${id}" class="add">＋ ${title}</button>`;
function editForm(){
  const isBoss=kind==="boss", isCard=kind==="card";
  const list=isBoss?relicChoices:rewards;
  const act=actOf(run.floor);
  const ask = isBoss || isCard;
  return `${ask?`<div class="panel">
    <div class="line"><h2>${isCard?"報酬カード":"提示されたレリック"}</h2>
    ${isCard?select("size",{"1":"1枚","2":"2枚","3":"3枚","4":"4枚"},list.length,"報酬の枚数"):select("bossAct",{1:"Act 1",2:"Act 2"},Math.min(act,2),"ボスのAct")}</div>
    <p>候補を押して変更できます。スキップも一緒に比較します。${isBoss?"Act 1は17階、Act 2は34階の報酬として計算します。":""}</p>
    ${list.map((id,i)=>`<div class="candidate"><button data-choice="${i}"><small>0${i+1}</small> ${jp(id)} <span>変更</span></button>
      ${isCard?`<button data-plus="${i}" aria-pressed="${id.endsWith("+")}" aria-label="${i+1}枚目を強化">＋</button>`:""}</div>`).join("")}
  </div>`:""}
  <div class="panel">
    <div class="line"><h2>今のラン</h2><button id="import">セーブを読み込む</button></div>
    <p>IRONCLAD.autosave または JSON を端末内だけで処理します。</p>
    <div class="numbers">${isBoss?"":number("floor","階",1,51)}${number("hp","現在HP",1,999)}${number("max_hp","最大HP",1,999)}${number("gold","ゴールド",0,9999)}${number("energy_master","エナジー",1,9)}</div>
    <div class="settings"><label>Act ${act} のボス${select("boss",bosses[act],run.boss,"ボス")}</label>
    ${isCard?`<label>報酬の種類${select("room_kind",{1:"通常戦",2:"エリート戦",7:"ボス戦"},run.room_kind,"報酬の種類")}</label>`:""}</div>
    <div class="line"><h3>デッキ <small>${total(run.deck)} 枚</small></h3>${buttons("addCard","カード")}</div>
    <div class="inventory">${Object.entries(run.deck).map(([id,n],i)=>`<div><span>${jp(id)}</span>
      ${vocab.cards[id+"+"]||id.endsWith("+")?`<button data-up="${i}" title="強化切替">${id.endsWith("+")?"戻す":"強化"}</button>`:""}
      <button data-minus="${i}" aria-label="${jp(id)}を減らす">−</button><b>${n}</b><button data-more="${i}" aria-label="${jp(id)}を増やす">＋</button></div>`).join("")}</div>
    <div class="line"><h3>レリック <small>${run.relics.length} 個</small></h3>${buttons("addRelic","レリック")}</div>
    <div class="chips">${run.relics.map((x,i)=>`<button data-drop="${i}" title="${x}を外す">${jp(x)}　×</button>`).join("")}</div>
    <button class="plain" id="reset">初期デッキと所持品に戻す</button>
  </div>`;
}

function bindEditor(){
  if(kind==="neow"){
    $("four").onclick=()=>{short=false;render()};
    $("two").onclick=()=>{short=true;render()};
    $("openingBoss").onchange=e=>{openingBoss=+e.target.value;render()};
    if(short) return;
    [0,1,2].forEach(i=>$("slot"+i).onchange=e=>{
      bonuses[i]=e.target.value;
      if(!vocab.neow[bonuses[2]+"/"+cost]) cost="PERCENT_DAMAGE";
      render();
    });
    $("cost").onchange=e=>{cost=e.target.value;render()};
    return;
  }
  const available=Object.keys(vocab.cards).filter(x=>vocab.cards[x].reward&&!x.endsWith("+")).sort(byName);
  const bind=(key,fn)=>document.querySelectorAll("[data-"+key+"]").forEach(el=>el.onclick=()=>fn(+el.dataset[key]));
  bind("choice",i=>{
    const card=kind==="card";
    pick(card?"報酬カード":"ボスレリック",card?available:Object.keys(vocab.bosses).sort(byName),x=>{
      (card?rewards:relicChoices)[i]=x;
      render();
    });
  });
  bind("plus",i=>{rewards[i]=rewards[i].endsWith("+")?rewards[i].slice(0,-1):rewards[i]+"+";render()});
  if($("size")) $("size").onchange=e=>{
    const size=+e.target.value;
    rewards=rewards.slice(0,size);
    while(rewards.length<size) rewards.push(available.find(x=>!rewards.includes(x)));
    render();
  };
  function setFloor(r,f){
    r.floor=f;
    const list=bosses[actOf(f)];
    if(!list[r.boss]) r.boss=+Object.keys(list)[0];
  }
  if($("bossAct")) $("bossAct").onchange=e=>update(r=>setFloor(r,17*Number(e.target.value)));
  for(const field of ["floor","hp","max_hp","gold","energy_master","boss","room_kind"]){
    const element=$(field);
    if(!element) continue;
    element.onchange=()=>{
      const n=element.value==="" ? NaN : +element.value;
      update(r=>{
        if(field==="floor") setFloor(r,n);
        else r[field]=n;
        if(field==="max_hp" && n>0) r.hp=Math.min(r.hp,n);
      });
      element.value=run[field];
    };
  }
  const keys=Object.keys(run.deck);
  function change(r,id,d){
    r.deck[id]=(r.deck[id]||0)+d;
    if(!r.deck[id]) delete r.deck[id];
  }
  bind("more",i=>update(r=>change(r,keys[i],1)));
  bind("minus",i=>update(r=>change(r,keys[i],-1)));
  bind("up",i=>update(r=>{
    const id=keys[i];
    change(r,id,-1);
    change(r,id.endsWith("+")?id.slice(0,-1):id+"+",1);
  }));
  bind("drop",i=>update(r=>r.relics.splice(i,1)));
  $("addCard").onclick=()=>pick("デッキに追加",Object.keys(vocab.cards).sort(byName),id=>update(r=>change(r,id,1)));
  $("addRelic").onclick=()=>pick("所持レリック",Object.keys(vocab.relics).filter(x=>!run.relics.includes(x)).sort(byName),id=>update(r=>r.relics.push(id)));
  $("import").onclick=()=>$("file").click();
  $("reset").onclick=()=>{if(confirm("今のランの入力を初期状態に戻しますか？")) update(r=>Object.assign(r,fresh()))};
}

function stats(id,exact=false){
  const [item,penalty]=id.split("/");
  const games=Object.values(trials[kind]).filter(game=>game.some(([x,c])=>x===item&&(!exact||penalty===c)));
  let wins=0, others=0;
  for(const game of games){
    const win=game.find(([x])=>x===item)[2];
    wins+=win;
    others+=(game.map(x=>x[2]).reduce(sum)-win)/(game.length-1);
  }
  return {n:games.length,wins,gap:100*(wins-others)/games.length};
}
function records(input){
  if(kind!=="neow" && !(kind==="boss"&&input.act===1)) return "";
  const rows=input.choices.map(id=>{
    const {n,wins,gap}=stats(id);
    const specific=id.includes("/")&&!id.endsWith("/NONE")?stats(id,true):null;
    return `<tr><th>${label(id)}${specific?`<small>同じ代償では ${specific.wins} / ${specific.n} 勝</small>`:""}</th>
      <td>${n?(100*wins/n).toFixed(1)+"%":"—"}<small>${wins} / ${n} 勝</small></td>
      <td class="${gap>0?"pos":"neg"}">${n?(gap>0?"+":"")+gap.toFixed(1)+" pt":"—"}</td></tr>`;
  }).join("");
  return `<div class="panel"><div class="line"><h2>実際に選んだときの心臓撃破率</h2><small>${kind==="neow"?"200シード × 4択":"98シード × 3択"}</small></div>
    <p>同じシードで全候補を試し、その後はBotに任せた結果です。右列はその候補が出たシードで、ほかの選択肢の平均を何ポイント上回ったかを示します。</p>
    <table><thead><tr><th>候補</th><th>撃破率</th><th>他の候補との差</th></tr></thead><tbody>${rows}</tbody></table>
    <p>試行数が少ない候補は参考値です。${kind==="neow"?"代償つきの撃破率は全代償の合計です。":"集計はAct 1終了時の記録に限ります。"}現在の入力に対する勝率予測ではありません。</p></div>`;
}
function tip(id,s){
  if(kind==="neow"){
    const [gift,c]=id.split("/");
    return (c!=="NONE"?"代償は「"+costs[c]+"」です。":"")+gifts[gift][1];
  }
  if(id==="SKIP") return "今回は見送りが最上位です。"+(kind==="card"?"現在の"+total(s.deck)+"枚のまま進みます。":"新しいボスレリックは取得しません。");
  if(kind==="boss"){
    const notes={"Coffee Dripper":"休憩で回復できなくなります。ほかの回復手段と次のActのルートを確認しましょう。","Fusion Hammer":"休憩所で鍛冶ができなくなります。未強化の主力カードを確認しましょう。","Snecko Eye":"カードを引くたびにコストが変わります。低コスト札を連打する構成では特に注意が必要です。","Runic Pyramid":"ターン終了時に手札を捨てなくなります。手札が詰まる場合は廃棄手段が役立ちます。","Pandora's Box":"ストライクと防御が変化します。今の対象は計"+Object.entries(s.deck).filter(([k])=>/^(Strike_R|Defend_R)/.test(k)).reduce((a,[,b])=>a+b,0)+"枚です。"};
    return notes[id]||"今のデッキと所持レリックを使い、スキップを含めて比較しました。";
  }
  if(kind==="card") return "このカードを取るとデッキは"+(total(s.deck)+1)+"枚です。採用する場合は下のボタンで今のデッキに追加できます。";
  return jp(id)+"は今のデッキに"+s.deck[id]+"枚あります。そのうち1枚を"+(kind==="upgrade"?"強化":"削除")+"する候補です。";
}
function result(input,{values,best},bank){
  const ids=[...input.choices];
  if(values.length>ids.length) ids.push("SKIP");
  const id=ids[best];
  const sorted=values.map((x,i)=>({i,x})).sort((a,b)=>a.i===best?-1:b.i===best?1:b.x-a.x);
  const canApply=id!=="SKIP"&&["card","upgrade","remove"].includes(kind);
  $("answer").innerHTML=`<div class="panel">
    <div class="hero"><div class="tag">${svg("spark")} Stsbot のおすすめ</div>
      <h2>${label(id)}</h2><p>${tip(id,input)}</p>
      ${canApply?'<button id="apply">この選択をデッキに反映</button>':""}
    </div>
    <div id="contrast"></div>
    <div class="line"><h3>モデルの優先順位</h3><small>評価値</small></div>
    <ol>${sorted.map(({x,i},rank)=>`<li class="${best===i?"best":""}"><b>${rank+1}</b><div>${label(ids[i])}
      ${ids[i].includes("/")&&!ids[i].endsWith("/NONE")?"<small>"+costs[ids[i].split("/")[1]]+"</small>":""}</div><span>${x.toFixed(2)}</span></li>`).join("")}</ol>
    <p>値が高いほどBotが優先します。マップやポーションなど、入力にない情報は仮定を置いています。</p>
    </div>`;
  const current=version;
  if((kind==="card" || kind==="boss") && (total(run.deck)!==11 || run.relics.length!==1 || !run.relics.includes("Burning Blood") || Object.keys(starter.deck).some(k=>run.deck[k]!==starter.deck[k]))){
    evaluate(ort,session,vocab,bank,{...input,deck:starter.deck,relics:starter.relics}).then(base=>{
      if(current!==version || base.best===best)return;
      $("contrast").innerHTML=`<p>カードとレリックだけを初期状態に戻すと、同じ候補でも「${label(ids[base.best])}」が最上位です。</p>`;
    }).catch(console.warn);
  }
  showJump();
  if(canApply) $("apply").onclick=()=>{
    update(r=>{
      if(kind!=="card" && !--r.deck[id]) delete r.deck[id];
      if(kind!=="remove"){
        const key=kind==="upgrade"?id+"+":id;
        r.deck[key]=(r.deck[key]||0)+1;
      }
    });
    if($("error").hidden){
      version++;
      $("jump").hidden=true;
      $("answer").innerHTML='<div class="panel"><h2>デッキに反映しました</h2><p>次の相談を選ぶか、入力を変更してください。</p><button id="again">もう一度比較</button></div>';
      $("again").onclick=render;
    }
  };
}

function showJump(){
  const heading=document.querySelector(".hero h2");
  $("jump").hidden=!heading || $("answer").getBoundingClientRect().top<innerHeight-50;
  if(heading) $("jump").textContent="おすすめ　"+heading.textContent+"　↓";
}
$("jump").onclick=()=>$("answer").scrollIntoView();
window.addEventListener("scroll",showJump,{passive:true});

async function render(){
  const ticket=++version;
  disposeDemo?.();
  disposeDemo=null;
  $("jump").hidden=true;
  kind=Object.hasOwn(titles,location.hash.slice(1))?location.hash.slice(1):"home";
  document.querySelectorAll("nav a").forEach(a=>a.classList.toggle("on",a.hash==="#"+kind));
  $("title").textContent=titles[kind];
  const demo=kind==="demo"||kind==="home";
  const versionLabel=demo?"":modelVersion("ironclad");
  document.querySelector(".profile").innerHTML=`<span>${demo?"4キャラ対応":"アイアンクラッド"}</span> ${versionLabel} <b>A20H</b>`;
  document.querySelector(".columns").hidden=$("records").hidden=demo;
  $("theater").hidden=!demo;
  if(demo){
    $("answer").replaceChildren();
    if(kind==="home"){
      disposeDemo=mountHome($("theater"),loadIron,(move,frame)=>combatLabel(move,frame,jp));
      if(["#versions","#double","#v1.10","#v1.11","#v1.12","#v1.13","#v1.14","#v1.15"].includes(location.hash)) showVersions();
      if(location.hash==="#wins")requestAnimationFrame(()=>$("wins")?.scrollIntoView({block:"start"}));
      if(/^#compare(?:\/|$)/.test(location.hash))requestAnimationFrame(()=>$("modelMatch")?.scrollIntoView({block:"center"}));
      return;
    }
    $("status").textContent="モデルを準備中";
    $("theater").innerHTML='<div class="panel pending">'+svg("bot")+'ランを準備中です。</div>';
    try{
      const [battles,catalog]=await Promise.all([fetchFile("battles/index.json"),fetchFile("run-cards.json?v=8")]);
      if(ticket===version) disposeDemo=mountDemo($("theater"),{loadIron,battles,catalog,tie:vocab.tie,jp,fetchFile,gifts,costs});
    }catch(e){
      if(ticket!==version)return;
      console.error(e);
      $("status").textContent="読み込み失敗";
      $("theater").innerHTML='<div class="panel">モデルと戦闘データを取得できませんでした。 <button id="retry">再試行</button></div>';
      $("retry").onclick=render;
    }
    return;
  }
  $("editor").innerHTML=kind==="neow"?neowForm():editForm();
  bindEditor();
  const input=state();
  $("records").innerHTML=records(input);
  const bad=!input.choices.length?"該当するカードがありません。":new Set(input.choices).size<input.choices.length?"同じ候補が重複しています。選び直してください。":
    kind==="boss"&&input.choices.some(id=>input.relics.includes(id))?"所持中のレリックが候補に含まれています。候補を変更してください。":"";
  if(bad){
    $("answer").innerHTML='<div class="panel">'+bad+'</div>';
    $("status").textContent="入力を確認";
    return;
  }
  $("status").textContent=session?"推論中…":"モデルを読み込み中";
  $("answer").innerHTML='<div class="panel pending">'+svg("bot")+(session?"推論中…":"初回は約50 MBを読み込みます。入力はこのまま変更できます。")+'</div>';
  try{
    const [,bank]=await Promise.all([loadIron(),loadBank()]);
    if(ticket!==version)return;
    const answer=await evaluate(ort,session,vocab,bank,input);
    if(ticket!==version)return;
    result(input,answer,bank);
    $("status").textContent="端末内で推論済み";
  }catch(e){
    console.error(e);
    if(ticket!==version)return;
    loadTask=null;
    $("status").textContent="推論停止";
    $("answer").innerHTML='<div class="panel"><p>推論に失敗しました。通信環境とWebAssemblyへの対応を確認してください。</p><button id="retry">再試行</button></div>';
    $("retry").onclick=render;
  }
}

$("help").onclick=()=>$("guide").showModal();
$("file").onchange=async e=>{
  const file=e.target.files[0];
  e.target.value="";
  if(!file)return;
  try{
    if(file.size>5e6)throw Error();
    let raw=(await file.text()).trim();
    if(!raw.startsWith("{")){
      const bytes=Uint8Array.from(atob(raw),(c,i)=>c.charCodeAt(0)^"key".charCodeAt(i%3));
      raw=new TextDecoder().decode(bytes);
    }
    const save=JSON.parse(raw);
    const cards=save.cards??save.master_deck;
    const next=fresh();
    next.deck={};
    for(const c of cards){
      const id=typeof c==="string"?c.replace(/\+1$/,"+"):c.id+(c.upgrades?"+":"");
      if(!Object.hasOwn(vocab.cards,id)||c.upgrades>1)throw Error();
      next.deck[id]=(next.deck[id]||0)+1;
    }
    next.relics=save.relics;
    next.floor=save.floor_num??1;
    next.hp=save.current_health??next.hp;
    next.max_hp=save.max_health??next.max_hp;
    next.gold=save.gold??next.gold;
    next.energy_master=save.energy_master??3;
    const known={"Slime Boss":55,Hexaghost:35,"The Guardian":63,Automaton:13,Champ:18,Collector:21,"Time Eater":66,"Awakened One":14,"Donu and Deca":26};
    const list=bosses[actOf(next.floor)];
    next.boss=list[known[save.boss]]?known[save.boss]:+Object.keys(list)[0];
    validate(next);
    update(r=>Object.assign(r,next));
    notice("読み込みました。ボス・階数・HP・エナジーなどを実際の画面と見比べてください。");
  }catch{notice("このファイルは読み込めません。アイアンクラッドの非Mod・Act 1〜3のセーブを確認してください。未対応カードや複数回の強化がある場合は手入力してください。")}
};
try{
  let versions;
  [vocab,names,trials,versions]=await Promise.all([fetchFile("vocab.json"),fetchFile("names.json?v=10"),fetchFile("trials.json"),fetchFile("versions.json?v=10").catch(()=>null)]);
  if(versions)setupVersions(versions,heroes,jp);
  try{const saved=JSON.parse(localStorage.getItem(memory));if(saved){validate(saved);run=saved}}catch{}
  window.onhashchange=()=>{notice();render();window.scrollTo(0,0)};
  render();
}catch{notice("データを読み込めませんでした。ページを再読み込みしてください。")}
