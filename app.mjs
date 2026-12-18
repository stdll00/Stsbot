import {decode, score} from "./policy.mjs";

const $ = id => document.getElementById(id);
const icon = name => `<svg aria-hidden="true"><use href="./icons.svg#${name}"/></svg>`;
const names = {
  Bash:"強打", Strike_R:"ストライク", Defend_R:"防御", "Shrug It Off":"受け流し",
  "Pommel Strike":"ポンメルストライク", Headbutt:"ヘッドバット", Armaments:"武装",
  "Second Wind":"セカンドウィンド", Feed:"捕食", Reaper:"死神", "Body Slam":"ボディスラム",
  "Battle Trance":"バトルトランス", Offering:"供物", "True Grit":"不屈の闘志",
  "Flame Barrier":"炎の障壁", "Reckless Charge":"無謀なる突進", "Twin Strike":"ツインストライク",
  "Anger":"怒り", "Cleave":"なぎ払い", "Iron Wave":"アイアンウェーブ", "Heavy Blade":"ヘヴィブレード",
  "Inflame":"発火", "Sword Boomerang":"ソードブーメラン", Dazed:"めまい", Wound:"負傷",
  "END_TURN":"ターン終了", "CONFIRM":"決定", "SKIP":"スキップ",
};
const card = text => text.endsWith("+") ? card(text.slice(0,-1)) + "+" : names[text] ?? text;
const monster = text => text.replace(/([a-z])([A-Z])/g,"$1 $2");
const signed = (x, digits = 0) => (x > 0 ? "+" : "") + x.toFixed(digits);
const delta = c => c.hp[0] - c.hp[1];
const extra = p => p.id.startsWith("confirmation");
const threat = p => p.incoming ? "被弾予告あり" : "被弾予告なし";
const badge = p => extra(p) ? '<span class="badge">追加検証</span>' : '<span class="badge gray">探索</span>';
let data, pair, entry, timer, weights, generation = 0;
const isBot = () => location.hash.split("/")[0] === "#bot";

async function get(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error("ファイルを取得できませんでした。");
  return response;
}

$("method").onclick = () => $("about").showModal();
$("reset").onclick = () => {
  for (const id of ["act","threat","card"]) $(id).value = "";
  filter(true);
};
for (const id of ["act","threat","card"]) $(id).onchange = () => filter(false);

function choose(next) {
  pair = next;
  entry = next?.cases[0];
}

function rememberCase() {
  if (!entry) return;
  const tab = isBot() ? "bot" : "analysis";
  history.replaceState(null, "", `#${tab}/${pair.id}/${entry.index}`);
}

function navigate() {
  const [,id,index] = location.hash.split("/");
  const next = data.pairs.find(p => p.id === id);
  if (next) {
    choose(next);
    entry = pair.cases.find(c => c.index === Number(index)) ?? entry;
    for (const key of ["act","threat","card"]) $(key).value = "";
    filter(false);
    $(pair.id).scrollIntoView({block:"nearest", inline:"nearest"});
  } else if (!pair) {
    filter(true);
  } else {
    render();
  }
  window.scrollTo(0,0);
}

function filter(reset) {
  const list = data.pairs.filter(p =>
    (!$("act").value || p.act === +$("act").value) &&
    (!$("threat").value || String(p.incoming) === $("threat").value) &&
    (!$("card").value || p.cards.includes($("card").value)));
  if (reset || !list.includes(pair)) choose(list[0]);
  $("count").textContent = list.length + " 件";
  $("pairs").innerHTML = list.map(p => `
    <button id="${p.id}" aria-pressed="${p === pair}">
      <strong>${card(p.cards[0])} <i>vs</i> ${card(p.cards[1])}</strong> ${extra(p) ? badge(p) : ""}
      <small>Act ${p.act}　${threat(p)}　${p.cases.length} 件</small>
    </button>`).join("");
  for (const p of list) $(p.id).onclick = () => {
    if (pair) $(pair.id).setAttribute("aria-pressed", "false");
    choose(p);
    $(p.id).setAttribute("aria-pressed", "true");
    render();
    if (matchMedia("(max-width: 850px)").matches) $("board").scrollIntoView();
  };
  $("pairs").scrollTop = 0;
  $("pairs").scrollLeft = 0;
  render();
}

function render() {
  clearInterval(timer);
  generation++;
  rememberCase();
  const bot = isBot();
  $("analysisTab").classList.toggle("active", !bot);
  $("botTab").classList.toggle("active", bot);
  document.querySelector("h1").textContent = bot ? "AI代打ち" : "初手の定石";
  if (!pair) {
    $("board").innerHTML = '<div class="panel message">該当する比較がありません。条件を変更してください。</div>';
  } else if (bot) {
    showBot();
  } else {
    analysis();
  }
}

function art(id) {
  const kind = id === "Bash" ? "hammer" : /Defend|Shrug|Armaments|Grit/.test(id) ? "shield" :
    /Strike|Reaper/.test(id) ? "blade" : "flare";
  return `<div class="art">${icon(kind)}</div>`;
}

function analysis() {
  const p = pair, n = p.cases.length;
  const [a,b] = p.cards.map(card);
  const results = [p.better,p.tied,p.worse];
  const labels = [a + "が有利","同じHP",b + "が有利"];
  const interpretation = !extra(p) ? "探索段階の候補です。別のシードでの追加検証が必要です。" :
    p.hp_ci_low > 0 ? `${a}から始めると、平均で${p.mean_hp_delta.toFixed(2)} HP多く残りました。` :
    "平均HP差の95%区間に0を含むため、どちらが有利かはっきりしません。";
  $("board").innerHTML = `
    <div class="panel summary">
      <div class="heading">${badge(p)} Act ${p.act} <span> / </span> ${threat(p)} <small>${n} 局面</small></div>
      <div class="duel">
        <div>${art(p.cards[0])}<div><small>初手 A</small><b>${a}</b></div></div>
        <i>VS</i>
        <div><div><small>初手 B</small><b>${b}</b></div>${art(p.cards[1])}</div>
      </div>
      <div class="metrics">
        <div>平均HP差 <small>A − B</small><b class="${p.mean_hp_delta < 0 ? "orange":"green"}">${signed(p.mean_hp_delta,2)} <em>HP</em></b></div>
        <div>平均差の95%区間<b>${signed(p.hp_ci_low,2)} <em>〜</em> ${signed(p.hp_ci_high,2)}</b></div>
        <div>Botの初手A選択率<b>${(p.selected/n*100).toFixed(1)}<em> %</em></b></div>
      </div>
      <div class="callout">${icon("spark")}<span>${interpretation}</span></div>
      <div class="split">
        <h2>戦闘終了時のHP比較</h2>
        <div class="bar">${results.map(v => `<div style="width:${100*v/n}%"></div>`).join("")}</div>
        <div class="legend">${results.map((v,i) => `<span><i></i>${labels[i]} <b>${v}</b>件</span>`).join("")}</div>
      </div>
    </div>
    <div class="panel plot">
      <h2>局面ごとのHP差 <a class="primary" href="#bot">${icon("bot")}この局面で代打ち ${icon("arrow")}</a></h2>
      <div id="chart"></div>
      ${casePicker(true)}
      <div id="comparison"></div>
    </div>
    <details class="panel"><summary>検証データの詳細</summary>
      <p>評価シード ${data.seed}　/　インデックス ${extra(p) ? "100〜299" : "50〜99"}　/　Botが初手Aを選択した回数 ${p.selected} / ${n}</p>
      <p>HP差の中央値 ${signed(p.median_hp_delta)}　/　両側符号検定 p = ${p.sign_p}　/　ポーション消費差の合計 ${signed(p.extra_potions)} 本　/　戦闘勝利数の差 ${signed(p.extra_wins)} 回</p>
      <p>HPは自動回復を含みます。詳しい抽出条件は「検証方法」を参照してください。</p>
    </details>`;
  const limit = Math.max(1,...p.cases.map(c => Math.abs(delta(c))));
  $("chart").innerHTML = `<div class="axis"><span>+${limit}</span>0<span>−${limit}</span></div>
    <div class="bars">${p.cases.map((c,i) => `<div title="#${c.index}　${signed(delta(c))} HP" data-i="${i}"><i
      class="${delta(c)>0?"up":delta(c)<0?"down":"zero"}" style="height:${Math.abs(delta(c))*48/limit}%"></i></div>`).join("")}</div>`;
  function update() {
    document.querySelectorAll(".bars > div").forEach((el,i) => el.classList.toggle("selected", p.cases[i] === entry));
    $("comparison").innerHTML = `<span>${a}　<b>${entry.hp[0]} HP</b></span>
      <span>${b}　<b>${entry.hp[1]} HP</b></span> <strong>差　${signed(delta(entry))} HP</strong>`;
  }
  setupPicker(update);
  $("chart").onclick = e => {
    const bar = e.target.closest("[data-i]");
    if (bar) {
      $("case").selectedIndex = +bar.dataset.i;
      $("case").onchange();
    }
  };
  update();
}

function casePicker(compare = false) {
  return `<div class="picker">
    <select id="case" aria-label="局面">${pair.cases.map(c => `<option ${c===entry?"selected":""}>#${c.index}　${c.floor}階　${monster(c.enemy)}</option>`).join("")}</select>
    ${compare && pair.cases.some(delta) ? '<button id="different">差が出た局面</button>' : ""}
    <button id="random" aria-label="ランダムな局面" title="ランダムな局面" ${pair.cases.length===1?"disabled":""}>${icon("shuffle")}</button>
  </div>`;
}

function setupPicker(change) {
  const picker = $("case");
  picker.onchange = () => {
    entry = pair.cases[picker.selectedIndex];
    rememberCase();
    change();
  };
  if ($("different")) $("different").onclick = () => {
    do {
      picker.selectedIndex = (picker.selectedIndex + 1) % pair.cases.length;
    } while (!delta(pair.cases[picker.selectedIndex]));
    picker.onchange();
  };
  $("random").onclick = () => {
    const n = pair.cases.length;
    picker.selectedIndex = (picker.selectedIndex + 1 + Math.floor(Math.random()*(n-1))) % n;
    picker.onchange();
  };
}

async function showBot() {
  const request = generation;
  const [a,b] = pair.cards.map(card);
  $("board").innerHTML = `
    <div class="panel sandbox">
      <div class="heading">${badge(pair)} Act ${pair.act} <span> / </span> ${threat(pair)}
        <a href="#analysis">比較に戻る ${icon("arrow")}</a></div>
      <h2>${a} <i>vs</i> ${b}</h2>
      ${casePicker()}
      <p>初手を指定するか、Botに任せてください。以降はBotが各手を採点し、事前に計算した分岐を進みます。</p>
      <div id="player" role="status">局面を読み込んでいます…</div>
    </div>`;
  setupPicker(render);
  try {
    const [fight, model] = await Promise.all([
      get(`./cases/${pair.id}-${entry.index}.json`).then(r => r.json()),
      weights ?? get("./policy.bin").then(r => r.arrayBuffer()).then(b => new Float32Array(b))
    ]);
    if (request !== generation) return;
    weights = model;
    play(fight);
  } catch {
    if (request === generation) $("player").textContent = "局面を読み込めませんでした。ページを再読み込みしてください。";
  }
}

function describe([,text,verb]) {
  const [name,target] = text.split(">");
  const prefix = {SELECT_CARD:"選択・",USE_POTION:"ポーション・",DISCARD_POTION:"破棄・"}[verb] ?? "";
  return prefix + card(name) + (target ? " → " + monster(target) : "");
}

function play(fight) {
  const vectors = decode(fight.vectors);
  let path, side, index, running;
  $("player").innerHTML = `
    <div id="scene"></div>
    <label>初手<select id="opening"><option value="-1">Botに任せる</option>
      ${pair.cards.map((c,i) => `<option value="${i}">${card(c)}から始める</option>`).join("")}</select></label>
    <div class="controls">
      <button class="primary" id="run"></button><button id="step">1手進む</button>
      <button id="finish">最後まで</button><button id="rewind">最初に戻す</button>
    </div>
    <div id="log"></div>`;
  function pause() {
    clearInterval(timer);
    running = false;
    $("run").innerHTML = icon("play") + (index ? "再開" : "代打ち開始");
  }
  function paint() {
    const done = index === path.length;
    for (const id of ["run","step","finish"]) $(id).disabled = done;
    $("rewind").disabled = !index;
    if (done) {
      pause();
      const hp = entry.hp[side], other = entry.hp[1-side];
      $("run").textContent = "終了";
      $("scene").innerHTML = `<strong>戦闘終了　${hp} HP</strong><p>${card(pair.cards[side])}から開始して${index}手。もう一方の初手なら${other} HP（差 ${signed(hp-other)} HP）</p>`;
      return;
    }
    const s = path[index];
    $("scene").innerHTML = `<strong>ターン ${s.turn}　/　${s.hp} <em> / ${s.max_hp} HP</em></strong>
      <p>ブロック ${s.block}　 エナジー ${s.energy}　 予告ダメージ 最大 ${s.incoming_max}</p>
      <p>敵　${s.enemies.map(([name,hp])=> monster(name) + "　" + hp + " HP").join("・") || "—"}</p>
      <div class="hand">${s.hand.map(c=>`<span>${card(c)}</span>`).join("")}</div>`;
  }
  function reset() {
    index = 0;
    pause();
    path = [fight.start];
    $("log").innerHTML = "";
    paint();
  }
  function step() {
    const s = path[index];
    try {
      const {pick, scores} = score(weights,vectors,s,data.tie);
      let action = pick;
      const forced = index === 0 && +$("opening").value !== -1;
      if (!index) {
        side = forced ? +$("opening").value : fight.actions.indexOf(pick);
        action = fight.actions[side];
        path.push(...fight.branches[side]);
      }
      const option = s.options.find(o => o[0] === action);
      const rows = s.options.map((o,i) => [o,scores[i]]).sort((x,y) => y[1]-x[1]);
      $("log").insertAdjacentHTML("afterbegin",`<details><summary>
        <small>${++index}手目　T${s.turn}</small>　${describe(option)} ${forced?"（指定）":""}</summary>
        <p>合法手の評価値（高いほど優先）</p>
        ${rows.map(([o,v])=>`<div>${o[0]===pick?"★ ":""}${describe(o)} <b>${v.toFixed(3)}</b></div>`).join("")}
      </details>`);
      paint();
    } catch {
      pause();
      $("player").textContent = "推論結果を確認できないため停止しました。再読み込みしてください。";
      index = path.length;
    }
  }
  $("opening").onchange = $("rewind").onclick = reset;
  $("step").onclick = () => { pause(); step(); };
  $("finish").onclick = () => { pause(); while (index < path.length) step(); };
  $("run").onclick = () => {
    if (running) return pause();
    running = true;
    $("run").textContent = "一時停止";
    timer = setInterval(step,1050);
    step();
  };
  reset();
}

try {
  data = await (await get("./experiments.json")).json();
  for (const id of new Set(data.pairs.flatMap(p=>p.cards))) $("card").add(new Option(card(id),id));
  $("layout").hidden = false;
  $("notice").hidden = true;
  navigate();
  window.addEventListener("hashchange", navigate);
} catch {
  $("notice").hidden = false;
  $("notice").textContent = "データを読み込めませんでした。サイトを再読み込みしてください。";
}
