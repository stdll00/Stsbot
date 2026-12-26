const keyReasons={route:"緑の鍵への道を確保",smoke:"緑の鍵のため戦闘を継続",ruby:"赤い鍵を優先",sapphire:"青い鍵を優先"};
const guideReasons={MAP:"体力と経路を評価",CAMPFIRE:"体力に応じて休憩・強化",DECK_SELECT:"強化するカードを評価",
  CARD_REWARD:"デッキに合う報酬を評価",BOSS_RELIC:"ボスレリックを評価"};
export function recommendation(frame){
  if(frame.rescue)return "3通りの山札で即敗北を確認・別の手を推奨";
  if(frame.keyGuard)return keyReasons[frame.keyGuard.reason]??"鍵を優先";
  if(frame.search?.stancePlan){
    const why={rush:"憤怒に入るときのドローを確保",calm:"1コストで平静に入る手段を確保",wrath:"憤怒に入るコストを軽減",guard:"スタンス変更時の防御を確保",upgrade:"噴火を強化して往復コストを回収"};
    return "循環の準備・"+why[frame.search.stancePlan];
  }
  if(frame.search?.deckPower){
    const names={image:"残像の重ねがけ",discard:"捨て札の回転",redraw:"手札の引き直し",wrath:"憤怒のコスト",calm:"平静でエナジーを回収",draw:"憤怒でドロー",block:"スタンス変更時の防御",cycle:"循環中の防御"};
    return "デッキパワー・"+names[frame.search.deckPower];
  }
  if(frame.search?.powerSamples)return frame.heart?"先読みで残像の発動を確認":"先読みで手札の回収と与ダメージを確認";
  if(frame.search?.supplies)return `矛と盾の${frame.search.turns}ターン目まで試し、デッキとHPを評価${frame.search.changed?"・推奨を変更":""}`;
  if(frame.search?.reserve)return `心臓戦へのHPとポーション温存を重視${frame.search.changed?"・推奨を変更":""}`;
  if(frame.search?.guard)return "脱出計画のループを回避";
  if(frame.city&&frame.search?.trials)return `第2幕ボス戦・${frame.search.turns}ターン先読み${frame.search.changed?"・推奨を変更":""}`;
  if(frame.search?.encounter&&frame.search.trials)return `エリート戦・${frame.search.turns}ターン先読み${frame.search.changed?"・推奨を変更":""}`;
  if(frame.silentAssist)return frame.silentAssist.startsWith("shop/")?"危険な呪いを店で削除":frame.silentAssist.startsWith("remove/")?"危険な呪いから優先して削除":"呪いを避けてイベントを選択";
  if(frame.deckGuide)return frame.kind==="CAMPFIRE"?"連戦に備えてHPを回復":"デッキとレリックの相性を評価";
  if(frame.search?.trials)return `${frame.heart?"心臓専用・":""}${frame.search.trials}通りの山札で${frame.search.turns}ターン先読み${frame.search.changed?"・推奨を変更":""}`;
  if(frame.heart)return "心臓戦専用モデル";
  if(frame.search?.pair===false)return "ボス連戦・通常モデル";
  if(frame.guide!=null)return guideReasons[frame.kind]??"攻略ガイド";
  if(frame.city)return "第2幕ボス専用モデル";
  return "";
}

// Only expose observations to the model. Edges are consulted after inference.
export async function decide(ort, session, bank, frame, tie) {
  // Student policies and previously ranked Ironclad frames already carry their logits.
  if (frame.scores) {
    const values = frame.scores;
    if (values.length !== frame.moves.length || !values.every(Number.isFinite)) throw Error("Invalid policy logits");
    const priority=frame.keyGuard?.action??frame.rescue?.action??frame.search?.action??frame.guide;
    const cutoff=Math.max(...values)-(frame.tie??0);
    const best=priority==null?values.findIndex(v=>v>=cutoff):frame.moves.findIndex(m=>m.id===priority);
    if(best<0)throw Error(frame.keyGuard?"Unavailable key action":frame.search?"Unavailable search action":"Unavailable guide action");
    return {values,best};
  }
  const n = frame.refs.length;
  const tokens = new Float32Array(n * 256);
  const relations = new Float32Array(3 * n * n);
  frame.refs.forEach((id, i) => {
    if ((id + 1) * 256 > bank.length) throw Error("Incomplete combat input");
    tokens.set(bank.subarray(id * 256, (id + 1) * 256), i * 256);
  });
  for (const link of frame.links) relations[link] = 1;
  const {combat,scores} = await session.run({
    tokens: new ort.Tensor("float32", tokens, [n, 256]),
    relations: new ort.Tensor("float32", relations, [3, n, n])
  });
  const values = frame.group
    ? frame.moves.map((_,i)=>scores.data[(n-frame.moves.length+i)*2+frame.group-1])
    : Array.from(combat.data.slice(-frame.moves.length));
  if (!values.length || !values.every(Number.isFinite)) throw Error("Invalid logits");
  let best = values.findIndex(value => value >= Math.max(...values) - tie);
  const reason=frame.protection?.reasons[frame.moves[best].id];
  if(reason){
    const subset={...frame.protection.filtered,group:frame.group};
    const retry=await decide(ort,session,bank,subset,tie);
    const action=subset.moves[retry.best].id;
    best=frame.moves.findIndex(m=>m.id===action);
    if(best<0||frame.protection.reasons[action])throw Error("Invalid protected move");
    if(reason==="lethal")frame.rescue={action};
    else frame.keyGuard={reason,action};
  }
  return {values, best};
}
