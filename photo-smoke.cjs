const assert = require('node:assert/strict');
const {chromium}=require('playwright-core');

(async()=>{
  const browser=await chromium.launch({channel:'chrome'});
  try {
    const page=await browser.newPage({viewport:{width:1320,height:960}});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    const base=process.env.LAB_URL || 'http://127.0.0.1:5050';
    await page.goto(base);
    await page.click('a[href="/images"]');
    const status=page.locator('#status');
    await page.waitForFunction(()=>!document.querySelector('#status').textContent.includes('Checking'));
    assert.equal(await page.locator('#analyze').isDisabled(),true);
    if(process.argv[2]){
      await page.setInputFiles('#file',process.argv[2]);
      await page.click('#analyze');
      await page.waitForSelector('#results .winner',{timeout:60000});
      assert.equal(await page.locator('#results .row').count(),15);
      assert.equal(await page.locator('#curves canvas').count(),3);
      assert.equal(await page.locator('#matrices td').count(),300);
      console.log(await page.locator('#results').innerText());
      if(process.argv.includes('--capture')){
        const study=await page.locator('#study').boundingBox();
        await page.screenshot({path:'classification.png',fullPage:true,
          clip:{x:0,y:0,width:1320,height:Math.floor(study.y)}});
        await page.locator('#study').screenshot({path:'learning.png'});
      }
      await page.selectOption('#measure','accuracy');
      await page.selectOption('#model','resnet18');
      await page.click('#analyze');
      await page.waitForSelector('#results .winner');
      assert.equal(await page.locator('#results .row').count(),5);
      await page.locator('#opacity').press('Home');
    } else {
      assert.match(await status.innerText(),/unavailable|Choose a photograph/);
    }
    await page.setInputFiles('#file',{name:'invalid.png',mimeType:'image/png',buffer:Buffer.from('invalid')});
    await page.waitForSelector('#status.error');
    assert.equal(await page.locator('#analyze').isDisabled(),true);
    await page.setViewportSize({width:390,height:844});
    assert.ok(await page.evaluate(()=>document.body.scrollWidth<=390));
    assert.deepEqual(errors,[]);
    console.log('Image lab checks passed');
  } finally {await browser.close()}
})();
