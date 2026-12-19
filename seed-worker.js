// The simulator and numpy encoder are loaded only for a user-supplied seed.
const indexURL="https://cdn.jsdelivr.net/pyodide/v0.27.7/full/";
let sim,py,bytes,columns;
async function fetchBytes(path){
  const res=await fetch(path);
  if(!res.ok)throw Error(path+" "+res.status);
  return new Uint8Array(await res.arrayBuffer());
}
async function setup(seed){
  importScripts(indexURL+"pyodide.js");
  const [runtime,engine]=await Promise.all([
    loadPyodide({indexURL,packages:["numpy"]}),
    fetchBytes("engine.wasm").then(buf=>WebAssembly.instantiate(buf))
  ]);
  sim=engine.instance.exports;
  py=runtime;
  await Promise.all(["trace.py","net.py","encoder.json","encoder.npz"].map(async file=>{
    const buf=await fetchBytes(file==="trace.py"?file+"?v=6":file);
    py.FS.writeFile(file,buf);
    if(file==="encoder.json"){
      const config=JSON.parse(new TextDecoder().decode(buf));
      columns=config.columns;
      bytes=config.tables.reduce((sum,[,dtype,shape])=>sum+Number(dtype.at(-1))*shape.reduce((a,b)=>a*b),0);
    }
  }));
  py.runPython("import sys; sys.path.insert(0,'.'); import trace as encoder_trace");
  sim.start(BigInt(seed));
}
function metrics(key,ptr) {
  const row=new Int32Array(sim.memory.buffer,ptr,columns[key].length);
  return Object.fromEntries(columns[key].map((k,i)=>[k,row[i]]));
}
onmessage=async ({data})=>{
  try{
    if(data.seed){
      await setup(data.seed);
      // Step the exact recorded prefix in the engine without encoding it again.
      for(const action of data.prefix){
        if(sim.step(action))throw Error("Replay ended before the requested decision");
      }
    }
    else{
      const done=sim.step(data.action);
      postMessage({events:metrics("events",sim.events()),end:done?metrics("ep_stats",sim.stats()):null});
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
