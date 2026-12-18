// Two original 4 × 4 illustration sheets, indexed from the upper left.
const roster = [
  [],
  ["Cultist","Chosen","TheCollector"],
  ["JawWorm","Maw","WrithingMass"],
  ["AcidSlime_S","AcidSlime_M","AcidSlime_L","SlimeBoss","SpikeSlime_S","SpikeSlime_M","SpikeSlime_L","Darkling","Apology Slime"],
  ["GremlinThief","GremlinTsundere","GremlinWarrior","GremlinFat","BanditChild"],
  ["GremlinWizard","Healer","TorchHead"],
  ["FuzzyLouseDefensive","FuzzyLouseNormal","Shelled Parasite","Lagavulin","FungiBeast"],
  ["Looter","Mugger","SlaverBlue","SlaverRed","SlaverBoss","BanditLeader"],
  ["Sentry","SpireSpear","Deca","Dagger","BronzeOrb","BookOfStabbing"],
  ["GremlinNob","GremlinLeader","BanditBear","GiantHead","Transient"],
  ["BronzeAutomaton","Centurion","TheGuardian","Champ","SpireShield","SphericGuardian","Orb Walker"],
  ["Spiker","Exploder","Repulsor","Donu","Hexaghost"],
  ["Byrd","AwakenedOne"],
  ["SnakePlant","Reptomancer","Serpent","Snecko"],
  ["TimeEater","Nemesis"],
  ["CorruptHeart"]
];
const colors={SlaverBlue:210,SlaverBoss:300,GremlinTsundere:150,GremlinWarrior:340,Healer:120,
  SpikeSlime_S:195,SpikeSlime_M:195,SpikeSlime_L:195,Darkling:220,Exploder:80,Repulsor:265,
  FuzzyLouseNormal:280,Chosen:130,SpireSpear:320,Deca:175,BronzeOrb:15};
function tile(index){
  return `--x:${index%4};--y:${Math.floor(index/4)}`;
}
export function portrait(name){
  const index=name?roster.findIndex(group=>group.includes(name)):0;
  return `<i aria-hidden="true" class="portrait" style="${tile(index<0?1:index)};--hue:${colors[name]??0}deg"></i>`;
}

const icons={
  attack:"M4 16 16 4 22 2 20 8 8 20M3 12l9 9M6 18l-4 4",
  defend:"M12 2 3 5v6q0 7 9 11 9-4 9-11V5ZM12 6v12",
  buff:"m3 13 9-10 9 10h-5v7H8v-7Z",
  debuff:"m3 11 9 10 9-10h-5V4H8v7Z",
  pile:"m2 8 10-5 10 5-10 5ZM2 12l10 5 10-5M2 16l10 5 10-5",
  energy:"M14 2 4 14h7l-1 8 10-12h-7Z"
};
export function icon(id){
  return `<svg class="symbol ${id}" viewBox="0 0 24 24" aria-hidden="true"><path d="${icons[id]}"/></svg>`;
}
export function forecast(u,text){
  const attack=u.intent.startsWith("ATTACK");
  const extra=u.intent.split("_").filter(k=>["BUFF","DEBUFF","DEFEND"].includes(k));
  const symbols=extra.map(k=>icon(k.toLowerCase())).join("");
  const damage=u.damage+(u.hits>1?"×"+u.hits:"");
  const body=attack?icon("attack")+"<b>"+damage+"</b>"+symbols:symbols+text;
  return `<span class="intent ${attack?"threat":""}" role="img" aria-label="${text}" title="${text}">${body}</span>`;
}

const art={
  Strike_R:0,Bash:1,"Heavy Blade":1,Bludgeon:1,"Body Slam":1,"Twin Strike":2,Clash:2,
  "Fiend Fire":3,Immolate:3,Combust:3,"Fire Breathing":3,Defend_R:4,"Shrug It Off":4,
  "Power Through":5,Impervious:5,Barricade:6,"Ghostly Armor":6,"Feel No Pain":6,
  Offering:7,Bloodletting:7,"Seeing Red":7,Shockwave:8,Thunderclap:8,"Battle Trance":9,
  Anger:10,Uppercut:10,Flex:10,"Flash of Steel":11,"Secret Weapon":11,Corruption:12,
  Burn:3,Void:12,Armaments:14,Metallicize:14,Apotheosis:15,Evolve:15
};
const types=["","攻撃","スキル","パワー","状態異常","呪い"];
const defaultArt=[9,0,9,8,13,12];
export function illustratedCard(c,jp,catalog,state=""){
  const id=c.name.replace(/\+$/,"");
  const type=catalog[c.name]?.type??catalog[id]?.type??(["Dazed","Slimed","Void","Wound","Burn"].includes(id)?4:0);
  const cost=c.cost===-1?"X":c.cost===-2?"–":c.cost;
  const label=jp(c.name);
  const stat=c.attack!=null?"攻撃 "+c.attack:c.guard!=null?"防御 "+c.guard:types[type];
  const index=art[id]??(c.guard!=null?4:defaultArt[type]);
  return `<div class="illustration type${type} ${state}" title="${label} ${stat}" style="${tile(index)}">
    <div class="painting"></div>
    ${cost==null?"":`<i aria-label="コスト ${cost}">${cost}</i>`}
    <b class="${id!==c.name?"upgraded":""}">${label}</b>
    <small>${stat}</small>
  </div>`;
}
