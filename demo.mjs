import {decide} from "./combat.mjs?v=3";
import {mountRun} from "./run.mjs?v=4";

const enemyNames = {
  SpikeSlime_S:"スパイクスライム小",AcidSlime_M:"アシッドスライム中",GremlinTsundere:"盾グレムリン",
  GremlinWizard:"魔術師",GremlinThief:"盗賊グレムリン",FuzzyLouseDefensive:"緑の虱",Looter:"盗賊",
  GremlinNob:"グレムリンノブ","Shelled Parasite":"殻付きパラサイト",Chosen:"選ばれし者",Byrd:"バード",
  SnakePlant:"スネークプラント",SlaverBlue:"青奴隷商人",SlaverRed:"赤奴隷商人",SlaverBoss:"タスクマスター",
  Healer:"ミスティック",Centurion:"百人隊長","Orb Walker":"オーブウォーカー",Spiker:"スパイカー",
  Repulsor:"リパルサー",Exploder:"爆発機",SphericGuardian:"球体ガーディアン",Dagger:"短剣",
  Reptomancer:"レプトマンサー",GiantHead:"大頭",Darkling:"ダークリング",Transient:"一過性の者",
  TimeEater:"タイムイーター",AwakenedOne:"目覚めし者",SpireShield:"尖塔の盾",SpireSpear:"尖塔の矛",
  Cultist:"狂信者", JawWorm:"ジョーワーム", Sentry:"セントリー", SlimeBoss:"スライムボス",
  SpikeSlime_L:"スパイクスライム", AcidSlime_L:"アシッドスライム",
  BronzeAutomaton:"オートマトン", BronzeOrb:"ブロンズオーブ", CorruptHeart:"堕落の心臓"
};
const potions = {
  BloodPotion:"血のポーション", SpeedPotion:"スピードポーション",
  PowerPotion:"パワーポーション", "Regen Potion":"再生ポーション", "Block Potion":"ブロックポーション",
  ColorlessPotion:"無色のポーション", "Weak Potion":"脱力ポーション", "Strength Potion":"筋力ポーション",
  "Ancient Potion":"古代のポーション",EnergyPotion:"エナジーポーション", "Energy Potion":"エナジーポーション",
  LiquidMemories:"液体の記憶",FearPotion:"恐怖ポーション", "Explosive Potion":"爆発ポーション",
  "Fruit Juice":"フルーツジュース", "Dexterity Potion":"敏捷性ポーション", SkillPotion:"スキルポーション",
  BlessingOfTheForge:"鍛冶場の祝福", "Swift Potion":"スイフトポーション",
  SteroidPotion:"ステロイドポーション", "Fire Potion":"火炎ポーション", GamblersBrew:"ギャンブラーの醸造酒"
};
const effects = {
  "Curl Up":"丸まり",Thievery:"窃盗",Anger:"怒り","Plated Armor":"プレートアーマー",Flight:"飛行",Malleable:"順応",
  "Generic Strength Up Power":"筋力上昇",Thorns:"トゲ",Explosive:"爆発",Slow:"鈍化","Life Link":"ライフリンク",
  Fading:"消滅",Shifting:"変動",Shackled:"筋力低下","Time Warp":"タイムワープ",Regenerate:"再生",
  Curiosity:"好奇心",Unawakened:"覚醒前",BackAttack:"背面攻撃",Hex:"呪詛",Regeneration:"再生",
  "Draw Reduction":"ドロー減少",Surrounded:"包囲",
  Vulnerable:"弱体", Weakened:"脱力", Strength:"筋力", Ritual:"儀式", Artifact:"アーティファクト",
  Frail:"脆弱", BeatOfDeath:"死の鼓動", Invincible:"無敵", Stasis:"停滞", Split:"分裂",
  "No Draw":"ドロー不可", NoBlockPower:"ブロック不可", Minion:"手下", "Painful Stabs":"痛みを伴う刺突"
};
const prompts = {
  CHOOSE:"手札に加えるカード", EXHAUST:"廃棄するカード", UPGRADE:"強化するカード", DUPLICATE:"複製するカード",
  TO_DRAW_TOP:"山札の一番上に戻すカード", DISCARD:"捨てるカード", TO_HAND:"手札に戻すカード"
};
const intents = {BUFF:"強化", DEFEND_BUFF:"防御・強化", DEBUFF:"弱体化", STRONG_DEBUFF:"弱体化", DEFEND:"防御", STUN:"スタン", DEFEND_DEBUFF:"防御・弱体", ESCAPE:"逃走", SLEEP:"睡眠"};
const results = {win:"勝利",loss:"敗北",escape:"逃走"};

function intent(e) {
  if(e.intent==="HIDDEN")return "予告非表示";
  if(e.intent==="UNKNOWN"){
    const move={CHARGE:"チャージ",PREP_SLAM:"大技の準備",SPLIT:"分裂",SPAWN_ORBS:"オーブ召喚",
      SPAWN_DAGGER:"短剣召喚",COUNT:"復活待ち",REBIRTH:"復活",REINCARNATE:"復活"}[e.special];
    return "？ "+(e.name==="Exploder"&&e.special==="BLOCK"?"自爆":move??"特殊行動");
  }
  const hit = e.damage + (e.hits > 1 ? "×" + e.hits : "");
  return e.intent.startsWith("ATTACK") ? "攻撃 " + hit + ({ATTACK_DEFEND:"＋防御",ATTACK_BUFF:"＋強化",ATTACK_DEBUFF:"＋弱体"}[e.intent]??"") : intents[e.intent]??"特殊";
}
function enemyName(e) {
  const suffix = ["Sentry","BronzeOrb","GremlinThief","Cultist","Spiker","Dagger","Darkling"].includes(e.name) && e.number ? e.number : "";
  return (enemyNames[e.name]??e.name) + suffix;
}

const shield = `<svg viewBox="0 0 100 100" aria-hidden="true">
  <path fill="#164f52" stroke="#99f4d7" stroke-width="3" d="M50 6 88 20 84 55Q78 78 50 94 22 78 16 55L12 20Z"/>
  <path fill="#258372" stroke="none" d="M50 12 19 24 22 53Q27 74 50 87Z"/>
  <path fill="#ffebb4" stroke="none" d="M50 16 59 35 54 61 70 55 70 62 54 68 55 78 45 78 46 68 30 62 30 55 46 61 41 35Z"/>
</svg>`;
const crystal = `<svg viewBox="0 0 100 100" aria-hidden="true" stroke="none">
  <path fill="#8d333b" stroke="#ffb68f" d="M50 5 82 29 76 67 50 94 24 67 18 29Z"/>
  <path fill="#fb8160" d="M50 5 64 35 50 76 36 35Z"/><path fill="#ffd3a2" d="M50 5 36 35 18 29Z"/>
  <path fill="#df564d" d="M50 5 82 29 64 35ZM24 67 36 35 50 76Z"/>
  <path fill="#ffc488" d="M50 23 56 40 50 60 44 40Z"/>
  <path stroke="#ffb68f" stroke-width="3" d="M8 40 13 68 31 84M92 40 87 68 69 84"/>
</svg>`;

function changes(edge) {
  return [[edge.dmg_dealt,"ダメージ"],[edge.block_gained,"ブロック"],[edge.hp_lost,"被ダメージ"],[edge.hp_healed,"回復"]]
    .filter(([n])=>n>0).map(([n,what])=>what+" "+n).join("　");
}

export function mountDemo(root,options) {
  root.innerHTML=`<div class="modes"><button id="fullRun">ランを通して観る</button><button id="singleFight">戦闘を比較</button></div><div id="player"></div>`;
  let cleanup;
  const run=root.querySelector("#fullRun"), fight=root.querySelector("#singleFight");
  function open(full) {
    cleanup?.();
    run.setAttribute("aria-pressed",full);
    fight.setAttribute("aria-pressed",!full);
    cleanup=mountPlayer(root.querySelector("#player"),options,full);
  }
  run.onclick=()=>open(true);
  fight.onclick=()=>open(false);
  open(true);
  return ()=>{cleanup();root.replaceChildren()};
}

function mountPlayer(root,options,full) {
  root.classList.toggle("run-view",full);
  const {ort,session,battles,tie,jp,fetchFile}=options;
  const el = id => document.getElementById(id);
  root.innerHTML = `
    <div class="demo-tools">
      ${full?`<label>移動<select id="floorJump" disabled></select></label>
      <button id="rewardPrev" disabled>前の報酬</button><button id="rewardNext" disabled>次の報酬 →</button>`:`
      <label>戦闘<select id="battle">${battles.map(b=>`<option>${b.floor}階　${b.title}</option>`).join("")}</select></label>
      <label>初手<select id="opener" disabled></select></label>`}
      <div class="transport">
        <button id="restart" title="最初から" aria-label="最初から">↺</button>
        <button id="prev" aria-label="1手戻る" title="1手戻る">◂</button>
        <button id="playback">一時停止</button>
        <button id="step" title="1手進む" aria-label="1手進む">▸</button>
        <select id="speed" aria-label="再生速度">${[0.5,1,2,4,8].map(x=>`<option value="${x}" ${x===1?"selected":""}>${x}倍</option>`).join("")}</select>
      </div>
    </div>
    ${full?`<div id="route"></div><div class="tripTools"><button id="showTrail">ルート</button><button id="showHP">回復・休憩</button></div>
    <dialog id="journey" aria-label="ランの記録"></dialog>`:""}
    <div class="demo-grid">
      <div class="battle-screen">
        <div id="arena"></div>
        <div id="nextMove" role="status"></div>
        <div id="hand"></div>
      </div>
      <div class="demo-side">
        <div class="demo-box"><h2>行動の評価値 <small id="timing"></small></h2>
          <div id="ranking"></div>
          <p>${full?"★ は端末で推論したモデルの選択です。評価値は勝率を表しません。":"数値が高いほどモデルが選びやすい手です。丸数字は敵、# は手札の位置です。"}</p>
        </div>
        <div class="demo-box"><h2>${full?"行動履歴":"戦闘ログ"} <small>新しい順</small></h2><div id="history"></div></div>
      </div>
    </div>
    <details id="loadout" class="demo-box"><summary>${full?"現在のデッキとレリック":"戦闘開始時のデッキとレリック"}</summary><div id="equipment"></div></details>
    ${full?`<div class="demo-box" id="allRewards"></div>
    <p class="demo-info">A20Hのランをネオーから再生。各局面で端末内のモデルが候補を採点します。敵の「？」にはシミュレーターの現在の行動名を添えています。相談用デッキとは独立しています。</p>`:`
    <p class="demo-info">A20Hの同じランから切り出した6戦です。シミュレーターで計算済みの盤面を使い、手を進めるたびに端末内で推論します。初手を変えると、その後の展開も比較できます。相談用のデッキは使いません。</p>`} `;

  let frames, bank, index, timer, generation=0, current, playing, busy;
  const trail=[];
  function numberEnemies(data) {
    for(const f of data){
      for(const e of f.enemies??[]){
        if(f.enemies.length>1)e.number="①②③④⑤"[e.slot];
      }
    }
  }
  function label(m,f) {
    if(m.verb==="SKIP") return "スキップ";
    if(m.verb==="END_TURN") return "ターン終了";
    if(m.verb==="CONFIRM") return "選択を確定";
    const name = potions[m.name] ?? jp(m.name);
    const target = f.enemies.find(e=>e.slot===m.target);
    return name + (target && f.enemies.length>1 ? " → "+enemyName(target) : "");
  }
  function unit(u,player,marked,damage) {
    const status = u.powers.map(([k,n])=>(effects[k]??jp(k))+(n>0?" "+n:"")).join("　");
    return `<div class="unit ${player?"player":"opponent"} ${marked?"marked":""} ${damage>0?"hurt":""}">
      <span class="intent" ${u.intent==="UNKNOWN"?'title="ゲームの？予告。補足はシミュレーターの現在の行動です"':""}>${player?"ブロック "+u.block:intent(u)}</span>
      <div class="emblem">${player?shield:crystal}${damage>0?`<b>−${damage}</b>`:""}</div>
      <strong>${player?"アイアンクラッド":enemyName(u)}</strong>
      <div class="life"><i style="width:${u.hp/u.max*100}%"></i></div>
      <b>${u.hp} / ${u.max}${!player && u.block?" ◇"+u.block:""}</b>
      <small title="${status}">${status}</small>
    </div>`;
  }
  function board(f,move,last,prev,step) {
    const many=f.enemies.length>1;
    el("arena").innerHTML=`
      <div class="hud"><b>ターン ${f.turn}　<span>${step}手目</span></b>
      <b>不足ブロック <em>${Math.max(0,f.incoming-f.block)}</em><span> ／ 敵の攻撃 ${f.incoming}</span></b></div>
      <div class="units ${f.enemies.length>3?"crowd":""} ${many?"many":""}">
        ${unit(f,true,false,prev?.hp-f.hp)}
        <div class="foes">${f.enemies.map(e=>{
          const before=prev?.enemies.find(p=>p.slot===e.slot && p.name===e.name);
          return unit(e,false,e.slot===move.target,before?.hp-e.hp);
        }).join("")}</div>
      </div>
      <div class="recent">${last ? last.label+"　"+changes(last.edge) : "戦闘開始"}</div>`;
    const selecting=prompts[f.purpose];
    const cards=selecting ? f.moves.filter(m=>m.verb==="SELECT_CARD") : f.hand;
    el("hand").innerHTML=`<div class="hand-head"><b>${selecting||"手札"}　<span>⚡ ${f.energy}</span></b><small>山札 ${f.draw}　捨て札 ${f.discard}</small></div>
      <div class="cards">${cards.map(c=>{
        const chosen=selecting?c.id===move.id:move.verb==="PLAY" && move.source===c.slot;
        const playable=selecting||f.moves.some(m=>m.verb==="PLAY" && m.source===c.slot);
        const cost=c.cost===-1?"X":c.cost===-2?"–":c.cost;
        return `<span class="${chosen?"chosen":playable?"":"dim"}">${selecting?"":`<i>${cost}</i>`}${jp(c.name)}</span>`;
      }).join("")||"手札なし"}</div>`;
  }
  function log() {
    el("history").innerHTML=trail.slice().reverse().map(t=>`<div><span>T${t.turn}</span><b>${t.label}</b><small>${changes(t.edge)}</small></div>`).join("") || "最初の一手を待っています";
    el("history").scrollTop=0;
  }
  function ranking(f,selected,values,best,describe) {
      const ranked=f.moves.map((m,i)=>({m,i,value:values[i]})).sort((a,b)=>b.value-a.value);
      const min=ranked.at(-1).value, span=ranked[0].value-min;
      el("ranking").innerHTML=ranked.map(({m,i,value})=>{
        const suffix=m.verb==="PLAY"?" #"+(m.source+1):"";
        const width=span?8+92*(value-min)/span:100;
        return `<div class="${m===selected?"picked":""}"><span>${i===best?"★ ":""}${describe(m,f)}<small>${suffix}</small></span><b>${value.toFixed(2)}</b><i style="width:${width}%"></i></div>`;
      }).join("");
      el("ranking").scrollTop=0;
  }
  function equipment(first) {
      const cards=Object.entries(first.deck);
      el("equipment").innerHTML=`<h3>デッキ　${cards.reduce((sum,[,n])=>sum+n,0)}枚</h3>
        ${cards.map(([name,n])=>`<span>${jp(name)}${n>1?" ×"+n:""}</span>`).join("")}
        <h3>レリック　${first.relics.length}個</h3>
        ${first.relics.map(name=>`<span>${jp(name)}</span>`).join("")}`;
  }
  function controls() {
    const done=!!trail.at(-1)?.edge.result;
    el("prev").disabled=busy||!trail.length;
    el("step").disabled=busy||done;
    el("playback").disabled=!frames;
    el("restart").disabled=!frames;
    el("playback").textContent=done?"再戦":playing?"Ⅱ 一時停止":"▶ 再生";
    root.classList.toggle("paused",!playing);
    el("status").textContent=!frames?"戦闘を読み込み中":done?"戦闘終了":busy?"端末内で推論中":playing?"端末内で推論・再生中":"一時停止中";
  }
  function schedule() {
    clearTimeout(timer);
    controls();
    if(playing&&!busy) timer=setTimeout(advance,2300/Number(el("speed").value));
  }
  function failure(e) {
    console.error(e);
    clearTimeout(timer);
    playing=false;
    busy=true;
    frames=null;
    controls();
    el("status").textContent="デモ停止";
    el("nextMove").innerHTML='戦闘データの読み込みか推論に失敗しました。<button id="againDemo">再試行</button>';
    el("againDemo").onclick=load;
  }

  async function infer() {
    const ticket=++generation;
    busy=true;
    schedule();
    const f=frames[index];
    try {
      const started=performance.now();
      const {values,best}=await decide(ort,session,bank,f,tie);
      if(ticket!==generation)return;
      const manual=!index && el("opener").value!=="";
      current=manual?f.moves.find(m=>m.id===+el("opener").value):f.moves[best];
      el("timing").textContent=Math.round(performance.now()-started)+" ms";
      ranking(f,current,values,best,label);
      el("nextMove").innerHTML=`<span>${manual?"指定した初手":"AIの選択"}</span><strong>${label(current,f)}</strong>`;
      board(f,current,trail.at(-1),frames[trail.at(-1)?.index],trail.length+1);
      log();
      busy=false;
      schedule();
    }catch(e){if(ticket===generation)failure(e)}
  }
  // Draw effects between the actual positions of the units, including on narrow screens.
  async function animateMove(f,edge,ticket,next=frames[edge.next]) {
    if(matchMedia("(prefers-reduced-motion: reduce)").matches)return;
    const arena=el("arena");
    const player=arena.querySelector(".player .emblem");
    const foes=arena.querySelectorAll(".opponent .emblem");
    const duration=380/Math.sqrt(Number(el("speed").value));
    function trace(from,to,color) {
      const a=from.getBoundingClientRect(), b=to.getBoundingClientRect();
      const dx=b.left+b.width/2-a.left-a.width/2, dy=b.top+b.height/2-a.top-a.height/2;
      const spark=document.createElement("i");
      spark.className="spark";
      spark.style.color=color;
      from.append(spark);
      const animation=spark.animate([
        {transform:"scale(.3)",opacity:0},
        {transform:`translate(${dx*.45}px,${dy*.45-24}px)`,opacity:1,offset:.45},
        {transform:`translate(${dx}px,${dy}px) scale(1.6)`,opacity:0}
      ],duration);
      return animation.finished.finally(()=>spark.remove());
    }
    if(edge.dmg_dealt){
      const target=arena.querySelector(".marked .emblem");
      await Promise.all((target?[target]:Array.from(foes)).map(unit=>trace(player,unit,"#ffedaa")));
    }else if(edge.block_gained){
      await player.animate([{filter:"none"},{filter:"drop-shadow(0 0 16px #78fff3)"},{filter:"none"}],duration).finished;
    }
    if(ticket!==generation || !next?.enemies || next.turn===f.turn)return;
    el("nextMove").innerHTML='<span>敵の行動</span><strong>'+f.enemies.map(intent).join(" ・ ")+'</strong>';
    const attacks=f.enemies.flatMap((e,i)=>e.damage>0?[trace(foes[i],player,"#ff875d")]:[]);
    await Promise.all([...attacks,new Promise(resolve=>setTimeout(resolve,duration*1.65))]);
  }
  async function advance() {
    if(busy||!current)return;
    const f=frames[index], edge=f.edges[current.id];
    if(!edge) return failure(Error("Missing simulator transition"));
    const ticket=generation;
    busy=true;
    schedule();
    el("status").textContent="行動中";
    try { await animateMove(f,edge,ticket) } catch(e) { console.warn(e) }
    if(ticket!==generation)return;
    busy=false;
    trail.push({index,edge,turn:f.turn,label:label(current,f)});
    if(!edge.result){
      index=edge.next;
      infer();
      return;
    }
    playing=false;
    current=null;
    schedule();
    log();
    el("arena").innerHTML=`<div class="outcome">${shield}<strong>${results[edge.result]}</strong>
      <b>${f.turn}ターン　${trail.length}手　残りHP ${edge.hp} / ${f.max}</b></div>`;
    el("nextMove").innerHTML=`<span>最後の一手</span><strong>${trail.at(-1).label}</strong>`;
    el("hand").innerHTML=`<div class="finish"><button id="replay">もう一度観る</button><button id="another">次の戦闘へ →</button></div>`;
    el("replay").onclick=start;
    el("another").onclick=()=>{
      el("battle").selectedIndex=(el("battle").selectedIndex+1)%battles.length;
      load();
    };
  }
  function start() {
    index=0;
    trail.length=0;
    playing=true;
    infer();
  }
  async function load() {
    const ticket=++generation;
    frames=null;
    bank=null;
    playing=false;
    busy=true;
    schedule();
    el("opener").disabled=true;
    el("opener").replaceChildren();
    for(const id of ["arena","hand","ranking","history","timing","equipment"])el(id).replaceChildren();
    el("nextMove").textContent="盤面を準備中…";
    const path="battles/"+battles[el("battle").selectedIndex].key;
    try {
      const [data,bytes]=await Promise.all([fetchFile(path+".json?v=4"),fetchFile(path+".bin",false)]);
      if(ticket!==generation)return;
      frames=data;
      bank=new Float32Array(bytes);
      const first=frames[0];
      numberEnemies(data);
      equipment(first);
      el("opener").add(new Option("AIに任せる",""));
      for(const m of first.moves){
        if(first.edges[m.id])el("opener").add(new Option(label(m,first),m.id));
      }
      el("opener").disabled=false;
      start();
    }catch(e){if(ticket===generation)failure(e)}
  }
  if(full){
    const dispose=mountRun(root,{...options,el,label,board,ranking,equipment,decide,changes,numberEnemies,enemyName,potions,
      animate:(f,next)=>animateMove(f,f.effect,generation,next),cancel:()=>generation++});
    return ()=>{dispose();root.replaceChildren()};
  }
  el("battle").onchange=load;
  el("opener").onchange=start;
  el("restart").onclick=start;
  el("speed").onchange=schedule;
  el("playback").onclick=()=>{
    if(trail.at(-1)?.edge.result)return start();
    playing=!playing;
    schedule();
  };
  el("step").onclick=()=>{playing=false;advance()};
  el("prev").onclick=()=>{playing=false;index=trail.pop().index;infer()};
  load();
  return ()=>{generation++;clearTimeout(timer);root.replaceChildren()};
}
