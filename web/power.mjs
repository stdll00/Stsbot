// Observable setup, activation and outcomes are distinct. A repeated hand is
// evidence for the recorded turn only, never an extrapolation past the damage cap.
const label={Vigilance:"警戒",Eruption:"噴火",FearNoEvil:"悪しきを恐れず",Tantrum:"かんしゃく",InnerPeace:"内なる平和",Adaptation:"猪突猛進","After Image":"残像"};
const card=name=>(label[name.replace(/\+$/,"")]??name.replace(/\+$/,""))+(name.endsWith("+")?"＋":"");
const amount=(powers,key)=>powers?.find(([name])=>name===key)?.[1]??0;

export function deckStatus(hero,{deck,relics=[]}){
  const n=name=>(deck[name]??0)+(deck[name+"+"]??0);
  const size=Object.values(deck).reduce((a,b)=>a+b,0);
  if(hero==="silent"){
    const image=n("After Image"),up=deck["After Image+"]??0;
    const discard=n("Acrobatics")+n("Calculated Gamble")+n("Prepared");
    const draw=n("Reflex"),energy=n("Tactician");
    return {
      title:image>=2?"残像を重ねられる":discard>=2&&draw&&energy?"捨て札でドローとエナジーを補充":"残像と捨て札",
      facts:[`残像 ${image}枚（強化済み${up}枚）`,`手札交換 ${discard}枚・反射 ${draw}枚・策士 ${energy}枚`],
      note:image>=2?"2枚とも発動すると、カードを使うたびにブロックを2得ます。":"残像が2枚あると手数の多いターンに役立ちます。"
    };
  }
  if(hero==="watcher"){
    const rush=n("Adaptation"),lotus=relics.includes("VioletLotus");
    const wrath=n("Tantrum")||deck["Eruption+"]?1:n("Eruption")?2:Infinity;
    const calm=n("InnerPeace")?1:n("Vigilance")?2:Infinity;
    const always=calm+wrath<=2+Number(lotus);
    const onAttack=!always&&n("FearNoEvil")>0&&wrath+1<=2+Number(lotus);
    const random=relics.includes("Snecko Eye");
    const eligible=rush&&(always||onAttack)&&!random;
    const guard=n("MentalFortress")+n("TalkToTheHand");
    const title=random?"コストが変動":eligible?(onAttack?"敵の攻撃時に循環候補":"スタンス循環の候補"):"スタンス循環の準備";
    const note=random?"スネッコアイで費用が変わるため、固定コストの循環判定は保留します。":
      !rush?"憤怒に入るたびに引く「猪突猛進」が不足。":
      !eligible?"平静と憤怒を往復するコストを回収できる組み合わせが不足。":
      size>16?"17枚以上のため、狙った手札に戻りにくい構成です。":
      !guard?"死の鼓動でHPを失う場合があります。":"ドローとエナジーの条件がそろっています。実際に回った回数は戦闘で確認します。";
    return {title,facts:[`猪突猛進 ${rush}枚・精神要塞と拒絶の手 ${guard}枚`,`平静解除で＋${lotus?3:2}　${onAttack?"攻撃時のみ":always?"往復コスト "+(calm+wrath):"往復に不足"}`],note};
  }
  if(hero==="ironclad"){
    const a=n("Corruption"),b=n("Dark Embrace"),c=n("Feel No Pain");
    return {title:a&&b&&c?"廃棄でドローと防御":"廃棄と防御",facts:[`堕落 ${a}枚・闇の抱擁 ${b}枚・無痛 ${c}枚`],note:"廃棄で使えるカードは減ります。繰り返しの成立は別に確認します。"};
  }
  const frost=n("Coolheaded")+n("Glacier")+n("Cold Snap")+n("Chill");
  return {title:"フロストと集中力",facts:[`フロスト生成 ${frost}枚・デフラグ ${n("Defragment")}枚`],note:"冷静、氷河、寒波、冷やしを集計。デフラグはオーブの効果を高めます。"};
}

export function bestCycle(frames){
  let best;
  for(let i=0;i<frames.length;i++){
    const start=frames[i];
    if(!start.play||start.position==null)continue;
    // The same plays must restore visible cards, stance and potions at
    // least twice in the same turn, with damage in each complete pass.
    for(let width=1;i+2*width<frames.length; width++){
      if(frames[i+2*width].turn!==start.turn||!frames[i+width-1].play)break;
      const points=[start];
      let balanced=true,safe=true;
      for(let j=i+width;j<frames.length;j+=width){
        const end=frames[j],last=points.at(-1);
        if(end.turn!==start.turn||end.position!==start.position||end.boss>=last.boss)break;
        let same=true;
        for(let k=0;k<width;k++){
          if(!frames[i+k].play||frames[i+k].play!==frames[j-width+k].play){same=false;break}
        }
        if(!same)break;
        balanced&&=end.energy>=last.energy;
        safe&&=end.hp>=last.hp;
        points.push(end);
      }
      const laps=points.length-1;
      if(laps<2)continue;
      const end=points.at(-1),damage=start.boss-end.boss;
      if(!best||laps>best.laps||laps===best.laps&&damage>best.damage){
        best={i,width,laps,points,damage,balanced,safe,sequence:frames.slice(i,i+width).map(f=>card(f.play)).join(" → ")};
      }
    }
  }
  return best;
}

function observed(f){
  const enemy=f.enemies?.find(e=>e.name==="CorruptHeart");
  const move=f.moves?.find(m=>m.id===f.chosen);
  const position=enemy&&f.kind==="COMBAT_TURN"&&!f.overflow&&f.piles&&f.hand?
    JSON.stringify([f.stance,f.potions,f.hand.map(c=>[c.name,c.cost]).sort(),
      ...["draw","discard","exhaust"].map(k=>Object.entries(f.piles[k]??{}).sort())]):null;
  return {turn:f.turn,position,play:move?.verb==="PLAY"?move.name:"",
    boss:enemy?.hp,hp:f.hp,energy:f.energy,image:amount(f.powers,"After Image"),beat:amount(enemy?.powers,"BeatOfDeath")};
}

function element(tag,text,cls){
  const e=document.createElement(tag);
  if(text!=null)e.textContent=text;
  if(cls)e.className=cls;
  return e;
}
function summary(loop){
  const first=loop.points[0],last=loop.points.at(-1);
  return `${loop.laps}周・${loop.damage}ダメージ　HP ${first.hp} → ${last.hp}　エナジー ${first.energy} → ${last.energy}`;
}
export function powerDetails(hero,inventory,frames){
  const profile=deckStatus(hero,inventory);
  const panel=element("details",null,"deckPower");
  panel.append(element("summary","デッキパワー　"+profile.title));
  for(const line of profile.facts)panel.append(element("p",line));
  panel.append(element("small",profile.note));
  if(frames.length){
    const rows=frames.map(observed),loop=bestCycle(rows);
    if(hero==="silent"){
      const peaks=Math.max(...rows.map(f=>f.image));
      const last=rows.at(-1);
      panel.append(element("p",`残像の発動は最大${peaks}　死の鼓動 ${last.beat}`));
    }
    if(loop)panel.append(element("p",loop.sequence),element("b",summary(loop)));
    else panel.append(element("p","心臓戦で同じ手順を2周以上した記録はまだありません。"));
  }
  return panel;
}

export function showPowerCases(host,cases,hero,jp,prior){
  const records=cases.filter(c=>c.hero===hero);
  const watcher=hero==="watcher";
  const tabs=element("div",null,"benchSets caseTabs");
  const view=element("div",null,"powerExample");
  tabs.setAttribute("role","group");
  tabs.setAttribute("aria-label","心臓戦の実例");
  for(const sample of records){
    const {frames,win}=sample;
    const button=element("button",`HP${frames[0].hp}で開始・${win?"撃破":"敗北"}`);
    button.type="button";
    tabs.append(button);
    button.onclick=()=>{
      for(const b of tabs.children)b.setAttribute("aria-pressed",String(b===button));
      const loop=watcher?bestCycle(frames):null;
      const index=frames.findIndex(r=>r.image>=2);
      const first=loop?loop.points[0]:frames[Math.max(index,0)];
      const title=loop?loop.sequence:`残像 ${deckCopies(sample.deck)}枚　発動は最大${Math.max(...frames.map(f=>f.image))}`;
      const verdict=loop?summary(loop):`${first.turn}ターン目に残像が2重に。死の鼓動は${first.beat}。`;
      const result=(n,won,hp)=>`${n}ターン目に${won?"HP"+hp+"で撃破":"敗北"}`;
      const old=sample.previous;
      view.replaceChildren(element("small",sample.code),
        element("h4",title),element("p",verdict),
        element("small",prior+"　"+result(old.turns,old.win,old.hp)),
        element("small","v1.14　"+result(frames.at(-1).turn,win,sample.hp)));
      const timeline=element("div",null,"powerTimeline");
      const steps=loop?loop.points:frames;
      const info=element("output");
      const slider=element("input");
      slider.type="range";slider.min="0";slider.max=String(steps.length-1);
      slider.setAttribute("aria-label",loop?"循環の周回数":"心臓戦の手順");
      slider.value=String(loop?loop.laps:Math.max(index,0));
      const bar=element("progress");bar.max=800;
      bar.setAttribute("aria-label","心臓の残りHP");
      function render(){
        const i=Number(slider.value),f=steps[i];
        info.textContent=`${f.turn}ターン目　${loop?i+"周後":(i+1)+"手目"}　心臓HP ${f.boss}`;
        bar.value=f.boss;
        const values=[["自分のHP",f.hp],["ブロック",f.block],...(loop?[["エナジー",f.energy]]:[["残像",f.image],["死の鼓動",f.beat]])];
        timeline.replaceChildren(...values.map(([name,n])=>{
          const cell=element("div");cell.append(element("small",name),element("b",String(n)));return cell;
        }));
      }
      slider.oninput=render;
      render();
      view.append(info,bar,timeline,slider,
        element("small",loop?"同じターンに同じ手順で手札・山札・捨て札・廃棄札とスタンスが戻り、毎周心臓のHPが減った区間です。":
          "各手の直前を表示。残像でブロックが増えても、攻撃や死の鼓動でHPが減ることがあります。"));
      const profile=deckStatus(hero,sample);
      const cards=element("details");
      const total=Object.values(sample.deck).reduce((a,b)=>a+b,0);
      const list=Object.entries(sample.deck).map(([id,n])=>jp(id)+(n>1?" ×"+n:"")).join("、");
      cards.append(element("summary",`デッキ${total}枚と組み合わせ`),...profile.facts.map(t=>element("p",t)),element("small",profile.note),element("p",list));
      view.append(cards);
    };
  }
  host.replaceChildren(tabs,view);
  tabs.firstChild.click();
}
function deckCopies(deck){return (deck["After Image"]??0)+(deck["After Image+"]??0)}
