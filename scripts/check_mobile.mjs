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
  await page.locator("#winLink").click();
  await page.locator("#wins .winList").waitFor();
  for(const width of [320,360,820]){
    await page.setViewportSize({width,height:850});
    assert(await page.locator("#wins").evaluate(e=>e.scrollWidth<=e.clientWidth));
  }
  await page.setViewportSize({width:360,height:850});
  for(const [hero,entry] of Object.entries(manifest.victories)){
    const card=page.locator(`#wins [data-hero="${hero}"]`);
    await card.waitFor();
    assert.equal(await card.locator(".winPath i").count(),entry.heart.length);
    assert.equal(await card.locator("strong").innerText(),String(entry.hp));
    await card.click();
    await page.locator(`#matchSamples [data-seed="${entry.seed}"][aria-pressed=true]`).waitFor();
    const win=page.locator("#matchResult>div").last();
    assert((await win.innerText()).includes("心臓撃破"));
    if(manifest.trial[hero]){
      assert.equal(await page.locator("#matchFrom").inputValue(),hero==="silent"?manifest.trial[hero].version:manifest.models[hero].version);
      assert((await win.innerText()).includes("検証版 "+entry.version));
    }
    await win.getByText("撃破の手").click();
    await page.waitForSelector("#intervene:enabled");
    assert((await page.locator("#runStats").innerText()).includes(entry.version));
    await page.goto(site+"/#wins");
  }
  await page.locator("#wins p a").click();
  await page.locator('#matchSamples [data-seed="5AVAEENDXTX7F"][aria-pressed=true]').waitFor();
  const results=page.locator("#matchResult>div");
  assert((await results.first().innerText()).includes("心臓撃破"));
  assert(!(await results.last().innerText()).includes("心臓撃破"));
  await page.goto(site+"/#versions");
  await chart.waitFor();
  await chart.locator("button[data-panel=trial]").click();
  assert.equal(await chart.locator("#benchStage").inputValue(),"57");
  for(const [i,cohort] of manifest.endgameAudit.entries()){
    await chart.locator("#benchGroup").selectOption(String(i));
    for(const stage of cohort.stages){
      await chart.locator("#benchStage").selectOption(String(stage.floor));
      assert.deepEqual(await buttons.locator("b").allInnerTexts(),stage.rows.map(r=>r[0]+"回"));
      assert((await chart.locator(".benchDetail").innerText()).includes("シードは"+stage.rows[1][1]+"件"));
    }
  }
  await chart.locator("button[data-panel=fresh]").click();
  assert.equal(await chart.locator("#benchStage").inputValue(),"57");
  await page.keyboard.press("Escape");
  await page.locator("#wins .doubleLink").click();
  await chart.locator('[data-panel="double"][aria-pressed="true"]').waitFor();
  assert.equal(await chart.locator("#benchStage").inputValue(),"55");
  for(const [i,cohort] of manifest.doubleAudit.entries()){
    await chart.locator("#benchGroup").selectOption(String(i));
    const followup=manifest.combinedTrial[cohort.hero];
    const scores=chart.locator(".followupScore");
    assert.equal(await scores.count(),followup?2:0);
    if(followup){
      assert((await scores.first().innerText()).includes(followup.results.arrivals.join(" → ")));
      assert((await scores.last().innerText()).includes(followup.confirmation.wins.join(" → ")));
    }
    for(const stage of cohort.stages){
      await chart.locator("#benchStage").selectOption(String(stage.floor));
      assert.deepEqual(await buttons.locator("b").allInnerTexts(),stage.rows.map(r=>r[0].toLocaleString("ja")+"回"));
      assert.deepEqual(await chart.locator(".benchDraws b").allInnerTexts(),
        stage.draws.map(row=>row.map(n=>n.toLocaleString("ja")).join(" → ")+"回"));
      assert.equal(await chart.locator(".benchRange").count(),cohort.versions.length-1);
      if(stage.interval)assert.match(await chart.locator(".benchRange").innerText(),/95%/);
    }
  }
  for(const width of [320,360,820]){
    await page.setViewportSize({width,height:850});
    assert(await chart.evaluate(el=>el.scrollWidth<=el.clientWidth));
  }
  await page.keyboard.press("Escape");
  await page.goto(site+"/#home");
  await page.locator("a.experimentLink").click();
  const stance=page.locator("#versions[open] #stanceBench");
  await stance.waitFor();
  assert.equal(new URL(page.url()).hash,"#v1.15");
  const next=manifest.stanceTrial.watcher.report;
  await stance.locator(".stanceArms summary").click();
  const more=manifest.stanceTrial.watcher.followup.combined;
  assert.deepEqual(await stance.locator(".stanceArms tr").last().locator("td").allInnerTexts(),
    more.floors[57].map(v=>v+"回"));
  for(const [i,group] of [next.combined,...next.draws,next.development.setup].entries()){
    await stance.locator(".stanceSets button").nth(i).click();
    const stats=stance.locator(".stanceStats");
    if(i===0){
      const detail=stats.locator(".stanceReview");
      await detail.locator("summary").click();
      const review=next.bossReview;
      for(const [j,key] of ["candidates","size","active","repeated","lost50","lost51"].entries()){
        assert.deepEqual(await detail.locator("tr").nth(j+1).locator("td").allInnerTexts(),
          review.map(v=>key==="size"?v.size.join("〜"):v[key]+"回"));
      }
    }
    assert.deepEqual(await stats.locator(".stanceCards strong").allInnerTexts(),
      [group.build.balanced,group.floors[56],group.floors[57]].map(v=>v.slice(0,2).join(" → ")));
    for(const [j,rows] of [Object.values(group.build),Object.values(group.floors)].entries()){
      await stats.locator(".stanceView button").nth(j).click();
      await stats.locator("summary").first().click();
      for(const [k,vals] of rows.entries()){
        for(const t of [0,1]){
          const cells=stats.locator("table").nth(t).locator("tr").nth(k+1).locator("td");
          assert.deepEqual(await cells.allInnerTexts(),vals.slice(t*2,t*2+2).map(n=>n.toLocaleString("en-US")+"回"));
        }
      }
      for(const width of [320,375,820]){
        await page.setViewportSize({width,height:850});
        assert(await stance.evaluate(el=>el.scrollWidth<=el.clientWidth));
      }
    }
  }
  await page.locator('[data-route="v1.14"]').click();
  const power=page.locator("#versions[open] #powerBench");
  await power.locator(".powerExample").waitFor();
  assert.equal(new URL(page.url()).hash,"#v1.14");
  for(const [j,hero] of ["watcher","silent"].entries()){
    const report=manifest.powerTrial[hero].report;
    await power.locator(".powerHeroes button").nth(j).click();
    const evidence=power.locator(".powerEvidence");
    await evidence.locator("summary").click();
    const counts=[manifest.powerTrial[hero].evidence.history,manifest.powerTrial[hero].evidence.fresh];
    const recorded=counts.map(({all:[n,w]})=>n?`${w} / ${n}`:"該当なし");
    const tables=evidence.locator("table");
    const wins=manifest.powerTrial[hero].evidence.rematch.wins.slice(0,2);
    assert.deepEqual(await tables.first().locator("tr").nth(1).locator("td").allInnerTexts(),wins.map(n=>n+"回"));
    assert.deepEqual(await tables.last().locator("tr").nth(1).locator("td").allInnerTexts(),recorded);
    const view=power.locator(".powerExample");
    for(const i of [0,1]){
      await power.locator(".caseTabs button").nth(i).click();
      assert((await view.innerText()).includes(j?"残像":i?"4周":"17周"));
      const slider=view.locator("input");
      await slider.press("Home");
      const first=await view.locator("output").innerText();
      await slider.press("End");
      assert.notEqual(await view.locator("output").innerText(),first);
      await view.locator("summary").click();
      for(const width of [320,375,820]){
        await page.setViewportSize({width,height:850});
        assert(await power.evaluate(el=>el.scrollWidth<=el.clientWidth));
      }
    }
    for(const [i,data] of [report.combined,...report.draws,report.fixed].entries()){
      await power.locator(".powerSets button").nth(i).click();
      const rows=power.locator(".supplyStats:not(.powerEvidence)>table tr");
      for(const [n,floor] of [34,50,55,56,57].entries()){
        assert.deepEqual(await rows.nth(n+1).locator("td").allInnerTexts(),data.floors[floor].slice(0,2).map(n=>n+"回"));
      }
    }
  }
  await page.locator('[data-route="v1.13"]').click();
  const route=page.locator("#versions[open] #routeBench");
  await route.waitFor();
  assert.equal(new URL(page.url()).hash,"#v1.13");
  for(const spec of [manifest.bossTrial.watcher,manifest.deckTrial.watcher]){
    await page.locator(`[data-route="${spec.version}"]`).click();
    for(const [i,r] of [spec.report.combined,...spec.report.draws].entries()){
      await route.locator(".routeSets button").nth(i).click();
      const first=await route.locator("tr").nth(1).locator("td").allInnerTexts();
      if(r.floors){
        assert.deepEqual(first,r.floors["55"].slice(0,2).map(n=>n+"回"));
        assert.deepEqual(await route.locator(".routeRate strong").allInnerTexts(),r.floors["55"].slice(0,2).map(n=>(100*n/r.entrances).toFixed(1)+"%"));
        await route.locator("summary").click();
        const mean=r.common.hp.map(n=>(n/r.common.count).toFixed(1)).join(" → ");
        assert((await route.locator("details").innerText()).includes(mean));
      }else{
        assert.deepEqual(first,r.totals.map(([n,,hp])=>(hp/n).toFixed(1)));
        await route.locator(".compareSets button").last().click();
        assert((await route.locator(".routeDetails").innerText()).includes("休憩所と店"));
      }
      for(const width of [320,375,820]){
        await page.setViewportSize({width,height:850});
        assert(await route.evaluate(el=>el.scrollWidth<=el.clientWidth));
      }
    }
    await route.locator(".supplyReplays a").first().click();
    const firstReplay=spec.examples[0];
    await page.waitForSelector(`#matchSamples [data-seed="${firstReplay.id??firstReplay.seed}"][aria-pressed=true]`);
    assert.equal(await page.locator("#matchVersions").innerText(),spec.examples[0].from+" → "+spec.version);
    await page.goto(site+"/#"+spec.version);
    await route.waitFor();
    assert.equal(await page.locator("#routeTabs [aria-pressed=true]").getAttribute("data-route"),spec.version);
  }
  await page.keyboard.press("Escape");
  await page.waitForURL(site+"/#home");
  await page.goto(site+"/#v1.11");
  const supply=manifest.supplyTrial.watcher;
  const preparation=page.locator("#versions[open] #supplyBench");
  await preparation.waitFor();
  assert.equal(new URL(page.url()).hash,"#v1.11");
  const {fresh:all,draws,history}=supply.report;
  for(const [i,group] of [all,...draws,history].entries()){
    await preparation.locator("button").nth(i).click();
    const rows=preparation.locator("tr");
    assert.deepEqual(await rows.nth(1).locator("td").allInnerTexts(),group.hp.map(n=>(n/group.starts).toFixed(1)));
    assert.deepEqual(await rows.nth(2).locator("td").allInnerTexts(),group.arrivals.map(n=>n+"回"));
    assert.deepEqual(await rows.nth(4).locator("td").allInnerTexts(),group.wins.map(n=>n+"回"));
    if(group.isolated)await preparation.locator("summary").click();
    for(const width of [320,375,820]){
      await page.setViewportSize({width,height:850});
      assert(await preparation.evaluate(el=>el.scrollWidth<=el.clientWidth));
    }
  }
  await preparation.locator(".supplyReplays a").first().click();
  await page.waitForSelector(`#matchSamples [data-seed="${supply.examples[0].seed}"][aria-pressed=true]`);
  assert.equal(await page.locator("#matchVersions").innerText(),"v1.10 → v1.11");
  await page.goto(site+"/#v1.10");
  await chart.locator('[data-panel="horizon"][aria-pressed="true"]').waitFor();
  for(const [i,cohort] of manifest.searchAudit.entries()){
    await chart.locator("#benchGroup").selectOption(String(i));
    assert.equal(await chart.locator("#benchStage").inputValue(),String(cohort.primary));
    const spec=manifest.searchTrial[cohort.hero];
    assert.equal(await chart.locator(".trialLinks a").count(),spec?.examples.length??0);
    for(const stage of cohort.stages){
      await chart.locator("#benchStage").selectOption(String(stage.floor));
      assert.deepEqual(await buttons.locator("b").allInnerTexts(),stage.rows.map(r=>r[0].toLocaleString("ja")+"回"));
      assert.deepEqual(await chart.locator(".benchDraws b").allInnerTexts(),
        stage.draws.map(row=>row.map(n=>n.toLocaleString("ja")).join(" → ")+"回"));
      if(stage.interval)assert.match(await chart.locator(".benchRange").innerText(),/95%/);
    }
    for(const width of [320,360,820]){
      await page.setViewportSize({width,height:850});
      assert(await chart.evaluate(el=>el.scrollWidth<=el.clientWidth));
    }
  }
  await chart.locator(".trialLinks a").first().click();
  const seed=manifest.searchTrial.watcher.examples[0].seed;
  await page.locator(`#matchSamples [data-seed="${seed}"][aria-pressed=true]`).waitFor();
  await page.goto(site+"/#v1.10");
  await chart.locator('[data-panel="horizon"][aria-pressed="true"]').waitFor();
  await page.keyboard.press("Escape");
  const retry=manifest.stanceTrial.watcher.examples[0];
  let attempts=0;
  await page.route(url=>url.pathname===`/match-${retry.id??retry.seed}.json.gz`,route=>{
    if(++attempts===1)return route.fulfill({status:503});
    return route.fallback();
  });
  for(const {examples,version} of [...Object.values(manifest.doubleBoss),...Object.values(manifest.combinedTrial),...Object.values(manifest.searchTrial),...Object.values(manifest.supplyTrial),...Object.values(manifest.deckTrial),...Object.values(manifest.bossTrial),...Object.values(manifest.powerTrial),...Object.values(manifest.stanceTrial)]){
    for(const example of examples){
      const id=example.id??example.seed;
      await page.goto(site+"/#compare/"+id);
      await page.locator(`#matchSamples [data-seed="${id}"][aria-pressed=true]`).waitFor();
      assert.equal(await page.locator("#matchSamples [aria-pressed=true]").count(),1);
      assert.equal(await page.locator("#matchFrom").inputValue(),version==="v1.12"&&example.from==="v1.10"?"v1.12-deck":version);
      assert.equal(await page.locator("#matchVersions").innerText(),example.from+" → "+version);
      assert.equal(await page.locator("#matchResult .matchMove b").count(),2);
      if(version==="v1.14"||version==="v1.15"){
        if(version==="v1.15")assert((await page.locator("#matchResult .matchMove").last().innerText()).includes("循環の準備"));
        const details=page.locator("#matchResult .deckPower");
        assert.equal(await details.count(),2);
        await details.last().locator("summary").click();
        if(example.seed==="2ZDSSA54PJ2UN"){
          assert((await details.last().innerText()).includes("残像 2枚"));
          assert((await page.locator("#matchResult .matchMove b").last().innerText()).includes("残像"));
        }
      }
      if(version==="v1.12"||version==="v1.13"){
        const detail=page.locator("#matchResult .matchResources");
        await detail.locator("summary").click();
        const cells=detail.locator("tbody tr").first().locator("td button");
        for(const [i,unit] of ["HP","枚","本"].entries()){
          await detail.locator(".benchSets button").nth(i).click();
          const values=await cells.allInnerTexts();
          assert.equal(values.length,2);
          assert.equal(values[0],values[1]);
          assert(values[0].includes(unit));
        }
      }
      if(["v1.11","v1.12","v1.13"].includes(version)){
        assert.equal(await page.locator("#matchResult .matchHp").count(),2);
        assert((await page.locator("#matchResult .matchMove b").allInnerTexts()).every(Boolean));
        if(example.seed==="48HQBTB1WF73P"){
          assert((await page.locator("#matchResult .matchMove b").last().innerText()).includes("鋼のエッセンス"));
          assert((await page.locator("#matchResult .matchHp").last().innerText()).includes("55 / "));
        }
      }
      assert((await page.locator("#matchResult>div").last().innerText()).includes("検証版 "+version));
      await page.setViewportSize({width:320,height:850});
      assert(await page.locator("#matchResult").evaluate(el=>el.scrollWidth<=el.clientWidth));
    }
  }
  assert.equal(attempts,2);
  assert.deepEqual(heavy,[]);
  assert.deepEqual(errors,[]);
  console.log("Mobile layout, version history and lightweight comparison playback passed");
}finally{
  await browser.close();
}
