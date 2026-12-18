import {readFileSync} from "node:fs";
import assert from "node:assert/strict";
import * as ort from "../runs/advisor-site/ort.wasm.min.mjs";
import {evaluate} from "../runs/advisor-site/inference.mjs";
ort.env.wasm.numThreads=1;
const read=path=>readFileSync("runs/advisor-site/"+path);
const bank=new Float32Array(Uint8Array.from(read("vectors.bin")).buffer);
const v=JSON.parse(read("vocab.json"));
const session=await ort.InferenceSession.create(Uint8Array.from(read("ironclad.onnx")),{executionProviders:["wasm"]});
const fixtures=JSON.parse(readFileSync("runs/expected.json"));
let good=0;
for(const test of fixtures){
  const {values,best}=await evaluate(ort,session,v,bank,test.state);
  const err=Math.max(...values.map((x,i)=>Math.abs(test.values[i]-x)));
  console.log(test.key,err,best,test.best);
  if(best===test.best && err<0.001) good++;
}
assert.equal(fixtures.length,14);
assert.equal(good,fixtures.length);
