// Exercise the exact Pages artifact in a browser, without contacting a live site.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {resolve,sep} from "node:path";
import {chromium} from "../runs/site-test/node_modules/playwright-core/index.mjs";

const root=resolve("runs/advisor-site");
const manifest=JSON.parse(readFileSync(resolve(root,"versions.json"),"utf8"));
const {benchmark,comparisons}=manifest;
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
    await chart.locator("#benchGroup").selectOption("2");
    // A number can run into the next column even when the page itself fits.
    const overflow=await page.evaluate(()=>{
      const nodes=document.querySelectorAll(
        ".versionsBody, #versionBench, .benchBars, .benchBars button, .benchSets, .benchSets button, .benchHeader, .releaseChart, #versionTimeline article:first-child .versionMetrics div"
      );
      return [...nodes].filter(e=>e.scrollWidth>e.clientWidth+1).map(e=>e.innerText);
    });
    assert.deepEqual(overflow,[],"Overflow at "+width+"px: "+overflow.join(", "));
  }
  await page.setViewportSize({width:360,height:850});
  for(const [index,cohort] of [benchmark,...comparisons].entries()){
    await chart.locator("#benchGroup").selectOption(String(index));
    assert.equal(await buttons.count(),cohort.versions.length);
    assert((await chart.innerText()).includes(cohort.count.toLocaleString("ja-JP")+"シード"));
    for(const {floor,label,rows} of cohort.stages){
      await chart.locator("#benchStage").selectOption(String(floor));
      for(const [i,version] of cohort.versions.entries()){
        const row=buttons.nth(i);
        assert.equal(await row.locator("code").innerText(),version);
        assert.equal(await row.locator("b").innerText(),rows[i][0].toLocaleString("ja-JP")+"回");
        await row.click();
        assert.equal(await row.getAttribute("aria-pressed"),"true");
        assert.equal(await chart.locator(".benchBars button[aria-pressed=true]").count(),1);
        const detail=await chart.locator(".benchDetail").innerText();
        assert(detail.includes(label)&&detail.includes(version));
        if(i)for(const n of rows[i].slice(1))assert(detail.includes(n.toLocaleString("ja-JP")+"件"));
      }
    }
  }
  assert.equal(manifest.seedAudit.length,8);
  assert(await chart.locator(".benchMethod").isHidden());
  for(const panel of ["fixed","fresh"]){
    await chart.locator(`button[data-panel="${panel}"]`).click();
    assert.equal(await chart.locator(".benchSets [aria-pressed=true]").count(),1);
    assert(await chart.locator(".benchMethod").isVisible());
    for(const [i,cohort] of manifest.seedAudit.filter(row=>row.panel===panel).entries()){
      await chart.locator("#benchGroup").selectOption(String(i));
      assert((await chart.innerText()).includes(cohort.count.toLocaleString("ja-JP")+"シード"));
      for(const {floor,rows,interval} of cohort.stages){
        await chart.locator("#benchStage").selectOption(String(floor));
        for(const [j,[value]] of rows.entries()){
          assert.equal(await buttons.nth(j).locator("b").innerText(),value.toLocaleString("ja-JP")+"回");
        }
        const detail=await chart.locator(".benchDetail").innerText();
        if(interval)assert(detail.includes("95%")&&interval.every(x=>detail.includes(x.toFixed(2))));
        else if(panel==="fresh")assert(detail.includes("判断できません"));
      }
    }
  }
  await chart.locator("button[data-panel=published]").click();
  assert.equal(await chart.locator("#benchGroup").inputValue(),"4");
  assert.equal(await chart.locator("#benchStage").inputValue(),"57");
  for(const model of Object.values(manifest.models)){
    await page.locator(`.versionReplay[href="#compare/${model.example}"]`).click();
    // A previously viewed pair can remain visible until the hash change remounts the page.
    await page.locator(`#matchSamples [data-seed="${model.example}"][aria-pressed=true]`).waitFor();
    const runs=page.locator("#matchResult:not([hidden])>div");
    await runs.nth(1).waitFor();
    assert.equal(new URL(page.url()).hash,"#compare/"+model.example);
    assert.equal(await runs.count(),2);
    assert((await runs.last().innerText()).includes(model.version));
    await runs.last().locator("button").first().click();
    await page.waitForSelector("#intervene:enabled");
    assert((await page.locator("#runStats").innerText()).includes(model.version));
    await page.goto(site+"/#versions");
    await chart.waitFor();
  }
  assert.deepEqual(heavy,[]);
  assert.deepEqual(errors,[]);
  console.log("Mobile layout, version history and lightweight comparison playback passed");
}finally{
  await browser.close();
}
