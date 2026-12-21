// Exercise the exact Pages artifact in a browser, without contacting a live site.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {resolve,sep} from "node:path";
import {chromium} from "../runs/site-test/node_modules/playwright-core/index.mjs";

const root=resolve("runs/advisor-site");
const manifest=JSON.parse(readFileSync(resolve(root,"versions.json"),"utf8"));
const {benchmark,models:{silent}}=manifest;
const site="https://stsbot.test";
const browser=await chromium.launch(process.env.STSBOT_HEADLESS_SHELL?{}:{channel:"chrome"});
try{
  const page=await browser.newPage({locale:"ja-JP",viewport:{width:360,height:850}});
  const errors=[],heavy=[];
  page.on("pageerror",e=>errors.push(e.message));
  await page.route("**/*",async route=>{
    const url=new URL(route.request().url());
    const file=resolve(root,"."+(url.pathname==="/"?"/index.html":url.pathname));
    if(url.origin!==site||!file.startsWith(root+sep))return route.abort();
    if(/pyodide|seed-worker|\.onnx$|\.wasm$|\.npz$|vectors\.bin$|run\.(json|bin)$/.test(file)){
      heavy.push(url.pathname);
      return route.abort();
    }
    if(url.pathname==="/favicon.ico")return route.fulfill({status:204});
    await route.fulfill({path:file});
  });
  await page.goto(site+"/#versions");
  const chart=page.locator("#versions[open] #versionBench");
  await chart.waitFor();
  const buttons=chart.locator(".benchBars button");
  assert.equal(await buttons.count(),benchmark.versions.length);
  for(const width of [320,360,375,412,768,1280]){
    await page.setViewportSize({width,height:850});
    // A number can run into the next column even when the page itself fits.
    const overflow=await page.evaluate(()=>{
      const nodes=document.querySelectorAll(
        ".versionsBody, #versionBench, .benchBars, .releaseChart, #versionTimeline article:first-child .versionMetrics div"
      );
      return [...nodes].filter(e=>e.scrollWidth>e.clientWidth+1).map(e=>e.innerText);
    });
    assert.deepEqual(overflow,[],"Overflow at "+width+"px: "+overflow.join(", "));
  }
  await page.setViewportSize({width:360,height:850});
  for(const {floor,label,rows} of benchmark.stages){
    await chart.locator("select").selectOption(String(floor));
    for(const [i,version] of benchmark.versions.entries()){
      const row=buttons.nth(i);
      assert.equal(await row.locator("code").innerText(),version);
      assert.equal(await row.locator("b").innerText(),rows[i][0].toLocaleString("ja-JP")+"回");
      await row.click();
      assert.equal(await row.getAttribute("aria-pressed"),"true");
      assert.equal(await chart.locator("button[aria-pressed=true]").count(),1);
      const detail=await chart.locator(".benchDetail").innerText();
      assert(detail.includes(label)&&detail.includes(version));
    }
  }
  await page.locator(".versionReplay").first().click();
  const runs=page.locator("#matchResult:not([hidden])>div");
  await runs.first().waitFor();
  assert.equal(new URL(page.url()).hash,"#compare/"+silent.example);
  assert.equal(await runs.count(),2);
  assert((await runs.last().innerText()).includes(silent.version));
  await runs.last().locator("button").first().click();
  await page.waitForSelector("#intervene:enabled");
  assert((await page.locator("#runStats").innerText()).includes(silent.version));
  assert.deepEqual(heavy,[]);
  assert.deepEqual(errors,[]);
  console.log("Mobile layout, version history and lightweight comparison playback passed");
}finally{
  await browser.close();
}
