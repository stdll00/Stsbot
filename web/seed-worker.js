// The simulator and numpy encoder are loaded only for a user-supplied seed.
const indexURL="https://cdn.jsdelivr.net/pyodide/v0.27.7/full/";
let sim,py,bytes,columns,outcomes;
async function fetchBytes(path){
  for(let attempt=0;;attempt++){
    try{
      const res=await fetch(path);
      if(!res.ok)throw Object.assign(Error(path+" "+res.status),{status:res.status});
      return new Uint8Array(await res.arrayBuffer());
    }catch(error){
      if(attempt||error.status<500)throw error;
      await new Promise(resolve=>setTimeout(resolve,400));
    }
  }
}
// Pyodide and the simulator have separate WebAssembly heaps. Send only
// active branches and re-read memory.buffer after any possible growth.
function rollout(request){
  const buf=request.getBuffer("i32");
  const n=buf.shape[0];
  try{
    const ptr=sim.requests(n);
    new Int32Array(sim.memory.buffer,ptr,n*3).set(buf.data);
  }finally{buf.release()}
  const ptr=sim.rollout();
  if(!ptr)return undefined;
  return new Uint8Array(sim.memory.buffer,ptr,n*(bytes+4*columns.events.length+1));
}
async function setup(seed,hero,sha256,previous,search){
  const index=["ironclad","silent","defect","watcher"].indexOf(hero);
  if(index<0)throw Error("Unknown character");
  importScripts(indexURL+"pyodide.js");
  const [runtime,engine]=await Promise.all([
    loadPyodide({indexURL,packages:["numpy"]}),
    fetchBytes("engine.wasm"+self.location.search).then(buf=>WebAssembly.instantiate(buf))
  ]);
  sim=engine.instance.exports;
  py=runtime;
  const model=index?["policy.py",hero+".npz"]:["net.py","encoder.npz"];
  if(search?.protection)model.push("policy.py");
  const double=hero+(search?.double?.checkpoint===168?"-double-168.npz":"-double.npz");
  const late=search?.assist?"silent-value.npz":"late.npz";
  const planners={[late]:search?.sha256&&search,"act3.npz":search?.act3,[hero+"-city.npz"]:search?.city,[double]:search?.double};
  for(const [file,plan] of Object.entries(planners))if(plan)model.push(file);
  await Promise.all(["trace.py","encoder.json",...model].map(async file=>{
    const weights=index>0&&file===hero+".npz";
    const asset=weights&&previous?hero+"-previous.npz":file;
    const expected=weights?sha256:planners[file]?.sha256;
    const buf=await fetchBytes(asset+(expected?"?v="+expected:self.location.search));
    if(expected){
      const hash=new Uint8Array(await crypto.subtle.digest("SHA-256",buf));
      if(Array.from(hash,b=>b.toString(16).padStart(2,"0")).join("")!==expected)
        throw Error("Model version mismatch");
    }
    py.FS.writeFile(file,buf);
    if(file==="encoder.json"){
      const config=JSON.parse(new TextDecoder().decode(buf));
      columns=config.columns;
      outcomes=config.enums.outcome;
      bytes=config.tables.reduce((sum,[,dtype,shape])=>sum+Number(dtype.at(-1))*shape.reduce((a,b)=>a*b),0);
    }
  }));
  py.runPython("import sys; sys.path.insert(0,'.'); import trace as encoder_trace");
  py.globals.set("hero",hero);
  py.globals.set("rollout",rollout);
  py.globals.set("strategy",JSON.stringify(search??null));
  py.runPython("encoder_trace.setup(hero, encoder_trace.json.loads(strategy), rollout)");
  sim.start(BigInt(seed),index);
}
function metrics(key,ptr) {
  const row=new Int32Array(sim.memory.buffer,ptr,columns[key].length);
  return Object.fromEntries(columns[key].map((k,i)=>[k,row[i]]));
}
onmessage=async ({data})=>{
  try{
    if(data.seed){
      await setup(data.seed,data.hero,data.sha256,data.previous,data.search);
      // Step the exact recorded prefix in the engine without encoding it again.
      for(const action of data.prefix){
        if(sim.step(action))throw Error("Replay ended before the requested decision");
      }
    }
    else{
      const done=sim.step(data.action);
      const end=done?metrics("ep_stats",sim.stats()):null;
      if(end&&(end.ascension!==20||end.start_floor!==0||end.illegal_actions||
          ["NONE","UNIMPLEMENTED","ENGINE_ERROR"].includes(outcomes[end.outcome]))){
        throw Error("Invalid A20H run: "+outcomes[end.outcome]);
      }
      postMessage({events:metrics("events",sim.events()),end});
      if(done)return;
    }
    const ptr=sim.observe();
    py.globals.set("raw",new Uint8Array(sim.memory.buffer,ptr,bytes));
    const frame=JSON.parse(py.runPython("encoder_trace.encode(raw.to_py())"));
    const buf=py.runPython("bytes(encoder_trace.bank.extra)");
    const extra=buf.toJs();
    buf.destroy();
    postMessage({frame,extra},[extra.buffer]);
  }catch(error){postMessage({error:String(error)})}
};
