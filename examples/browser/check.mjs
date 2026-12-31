// Run with Playwright and its Chromium browser installed in this example.
import assert from "node:assert/strict";
import {stat} from "node:fs/promises";
import {chromium} from "playwright";

const browser=await chromium.launch({args:["--disable-gpu"]});
try {
  const page=await browser.newPage({viewport:{width:1344,height:970},acceptDownloads:true});
  const errors=[];
  page.on("pageerror",err=>errors.push(err.message));
  page.on("request",r=>{if(/^https?:/.test(r.url()))errors.push(r.url())});
  page.setDefaultTimeout(7500);
  const ready=async()=>{
    await page.waitForSelector('body[data-state="ready"],body[data-state="error"]');
    assert.equal(await page.getAttribute("body","data-state"),"ready",await page.textContent("#status"));
    assert.equal(await page.textContent("#exact"),"0");
    const counts=await page.evaluate(()=>["a","b","changed"].map(id=>Number(document.getElementById(id).textContent.replaceAll(",",""))));
    console.log("filtered",counts,await page.textContent("#status"));
    return counts;
  };
  await page.goto(new URL("Cutout-Lab.html",import.meta.url).href);
  const [a,b]=await ready();
  assert(b<=a);
  if(process.argv[2])await page.screenshot({path:process.argv[2],fullPage:true});
  await page.selectOption("#grid","8");
  const [a8,b8]=await ready();
  assert(b8<=a8);
  await page.selectOption("#grid","7");
  await ready();
  await page.selectOption("#grid","4");
  await page.selectOption("#refine","grids");
  const [a4,b4]=await ready();
  assert.equal(a4,a);
  assert(b4<=a4);
  await page.selectOption("#refine","contours");
  const [same,again]=await ready();
  assert.deepEqual([same,again],[a,b]);
  await page.selectOption("#grid","8");
  await page.uncheck("#errors");
  await page.selectOption("#sample","grass");
  await ready();
  await page.selectOption("#preset","0");
  await ready();
  await page.locator("#cut").press("ArrowLeft");
  await ready();
  assert.equal(await page.textContent("#value"),"127");
  await page.setViewportSize({width:375,height:728});
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  const png = await page.locator("#before").screenshot();
  await page.setInputFiles("#file",{name:"test.png",mimeType:"image/png",buffer:png});
  await page.waitForFunction(()=>document.querySelector("#sample").value==="custom");
  await ready();
  const [w,h]=(await page.textContent("#status")).split(" · ")[0].split(" × ").map(Number);
  const [download]=await Promise.all([page.waitForEvent("download"),page.click("#save")]);
  assert.equal(download.suggestedFilename(),"cutout-"+w+"x"+h+".bc7");
  assert.equal((await stat(await download.path())).size,16*Math.ceil(w/4)*Math.ceil(h/4));
  // An unreadable file must not re-enable a stale download on redraw.
  await page.setInputFiles("#file",{name:"bad.png",mimeType:"image/png",buffer:Buffer.from("invalid")});
  await page.waitForSelector('body[data-state="error"]');
  await page.selectOption("#grid","5");
  assert(await page.isDisabled("#save"));
  // Hold a decoded image until a later sample is fully processed.
  await page.evaluate(()=>{
    const decode=window.createImageBitmap.bind(window);
    window.createImageBitmap=async file=>{
      const bitmap=await decode(file);
      await new Promise(resolve=>{window.releaseImage=resolve;});
      return bitmap;
    };
  });
  await page.setInputFiles("#file",{name:"slow.png",mimeType:"image/png",buffer:png});
  await page.waitForFunction(()=>window.releaseImage!==undefined);
  await page.selectOption("#sample","fronds");
  await ready();
  await page.evaluate(()=>window.releaseImage());
  await page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(resolve)));
  assert.equal(await page.inputValue("#sample"),"fronds");
  assert.match(await page.textContent("#status"),/^169 × 121/);
  assert.deepEqual(errors,[]);
  console.log("PASS local import, cutout, grids, narrow screen, raw BC7 download and no network");
} finally { await browser.close(); }
