const assert = require('node:assert/strict');
const { chromium } = require('playwright-core');

(async () => {
  const browser = await chromium.launch({channel:'chrome'});
  try {
    const page = await browser.newPage({viewport:{width:1300,height:1050}});
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    page.setDefaultTimeout(10000);
    await page.goto(process.env.LAB_URL || 'http://127.0.0.1:5050');
    await page.waitForSelector('.row');
    await page.waitForSelector('#runtime:has-text("PyTorch")');
    assert.equal(await page.locator('.row').count(), 10);
    const capture = async path => {
      if (process.argv.includes('--capture')) await page.screenshot({path,fullPage:true});
    };
    await capture('preview.png');
    await page.click('#errors');
    await page.waitForSelector('.row');
    const label = (await page.innerText('#source')).split(' ').pop();
    assert.notEqual(await page.innerText('#result'), 'Digit '+label);
    await page.click('summary');
    assert.equal(await page.locator('td').count(),100);
    await capture('mistake.png');
    const heat = () => page.locator('#heat').evaluate(canvas => canvas.toDataURL());
    const before = await heat();
    await page.locator('#opacity').press('Home');
    assert.notEqual(await heat(), before);
    await page.click('#clear');
    const b = await page.locator('#pad').boundingBox();
    await page.mouse.move(b.x+145,b.y+40);
    await page.mouse.down();
    await page.mouse.move(b.x+145,b.y+260,{steps:20});
    await page.mouse.up();
    await page.waitForSelector('.row');
    assert.match(await page.innerText('#result'), /^Digit [0-9]$/);
    await page.setViewportSize({width:390,height:844});
    assert.ok(await page.evaluate(()=>document.body.scrollWidth<=390));
    assert.deepEqual(errors, []);
    console.log('Digit lab browser checks passed');
  } finally {
    await browser.close();
  }
})();
