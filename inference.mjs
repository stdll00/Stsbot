// Construct a variable-length noncombat observation. The input vocabulary contains
// individual token embeddings, never a prediction or a state/action lookup table.
export function inputs(v, bank, state) {
  const {kind, choices, deck, relics, boss, act} = state;
  const t = v.templates[kind + (kind === "neow" ? boss : act)];
  const fields = {
    ...state, act_boss_id: boss, deck_size: Object.values(deck).reduce((a,b)=>a+b,0),
    frozen_eye: +relics.includes("Frozen Eye"), runic_dome: +relics.includes("Runic Dome"),
    potion_slots: relics.includes("Potion Belt") ? 4 : 2,
  };
  const vector = id => {
    if (!Number.isInteger(id)) throw Error("入力に対応する特徴量がありません");
    return bank.subarray(256*id,256*(id+1));
  };
  function scalar(parts, hp=false) {
    const x = new Float32Array(256);
    function add(id, amount=1) {
      const y = vector(id);
      for(let i=0;i<256;i++) x[i] += amount*y[i];
    }
    for(const row of parts) {
      if(typeof row === "number") add(row);
      else add(v.fields[row][Math.min(fields[row],v.fields[row].length-1)]);
    }
    if(hp) v.hpCurve.forEach((id,i)=>add(id,Math.max(0,Math.min(1,state.hp/state.max_hp*10-i))));
    return x;
  }
  const rows = [scalar(t.GLOBAL),vector(t.VALUE),scalar(t.PLAYER,true)];
  const pairs = choices.map(id => {
    if(kind==="neow") return v.neow[id].refs;
    if(kind==="boss") return v.bosses[id];
    if(kind==="remove" || kind==="upgrade") return [v.cards[id].grid[deck[id]-1],v.cards[id][kind][1]];
    return v.cards[id][kind];
  });
  const items = () => {for (const [id] of pairs) rows.push(vector(id));};
  const isOption = kind==="boss" || kind==="neow";
  if(!isOption) items();
  for(const [name,n] of Object.entries(deck)) rows.push(vector(v.cards[name].deck[n-1]));
  for(const name of relics) rows.push(vector(v.relics[name]));
  for(let i=0;i<fields.potion_slots;i++) rows.push(vector(v.empty));
  const source = isOption ? rows.length : 3;
  if(isOption) items();
  rows.push(vector(t.ROOM));
  const first = rows.length;
  for(const [,id] of pairs) rows.push(vector(id));
  if(kind==="card" || kind==="boss") rows.push(vector(v.skip));
  const n = rows.length;
  const tokens = new Float32Array(n*256);
  const relations = new Float32Array(3*n*n);
  rows.forEach((row,i)=>tokens.set(row,i*256));
  for(let i=0;i<pairs.length;i++){
    const a = first+i, b = source+i;
    relations[n*n+a*n+b] = relations[n*n+b*n+a] = 1;
    if(kind==="card") for(let j=0;j<pairs.length;j++){
      if(i!==j) relations[b*n+source+j]=1;
    }
  }
  return {tokens,relations,n,first,group:t.group};
}

export async function evaluate(ort,session,v,bank,state) {
  const {tokens,relations,n,first,group} = inputs(v,bank,state);
  const {scores} = await session.run({
    tokens:new ort.Tensor("float32",tokens,[n,256]),
    relations:new ort.Tensor("float32",relations,[3,n,n])
  });
  const values = Array.from({length:n-first},(_,i)=>scores.data[(first+i)*2+group]);
  if(!values.length || !values.every(Number.isFinite)) throw Error("評価値が不正です");
  const best = values.findIndex(x=>x>=Math.max(...values)-v.tie);
  return {values,best};
}
