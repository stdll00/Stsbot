// Run the actual browser scorer over both continuations of every exported decision.
import {readFileSync} from "node:fs";
import {strict as assert} from "node:assert";
import {decode, score} from "../runs/pages/policy.mjs";

const read = path => readFileSync(new URL("../runs/pages/" + path, import.meta.url));
const weights = new Float32Array(Uint8Array.from(read("policy.bin")).buffer);
const {pairs, tie} = JSON.parse(read("experiments.json"));
let cases = 0, decisions = 0;
for (const pair of pairs) {
  const seen = new Set();
  for (const entry of pair.cases) {
    assert(!seen.has(entry.index));
    seen.add(entry.index);
    const fight = JSON.parse(read(`cases/${pair.id}-${entry.index}.json`));
    const vectors = decode(fight.vectors);
    assert.equal(fight.actions[entry.choice], fight.start.pick);
    for (const frame of [fight.start, ...fight.branches.flat()]) {
      const {scores} = score(weights, vectors, frame, tie);
      assert(scores.every(Number.isFinite));
      decisions++;
    }
    cases++;
  }
}
assert(cases > 0);
console.log(`Verified ${cases} cases, ${decisions} decisions across ${pairs.length} comparisons.`);
