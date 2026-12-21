// Only expose observations to the model. Edges are consulted after inference.
export async function decide(ort, session, bank, frame, tie) {
  // Student policies are evaluated alongside the observation in the worker.
  if (frame.scores) {
    const values = frame.scores;
    if (values.length !== frame.moves.length || !values.every(Number.isFinite)) throw Error("Invalid student logits");
    const best=frame.keyGuard?frame.moves.findIndex(m=>m.id===frame.keyGuard.action):values.indexOf(Math.max(...values));
    if(best<0)throw Error("Unavailable key action");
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
  const best = values.findIndex(value => value >= Math.max(...values) - tie);
  return {values, best};
}
