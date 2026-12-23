const assert=require('node:assert/strict');
const {chromium}=require('playwright-core');
const Tracker=require('./static/tracker.js');
const path=require('node:path');
const fs=require('node:fs/promises');

const tracker=new Tracker();
const obj=(x,label='dog')=>({box:[x,0,x+.2,.2],label,score:.9});
const ids=items=>tracker.update(items).map(t=>t.id);
assert.deepEqual(ids([obj(0),obj(.6)]),[1,2]);
assert.deepEqual(ids([obj(.55),obj(.05)]),[2,1]);
assert.deepEqual(ids([]),[]);
assert.deepEqual(ids([obj(.15),obj(.15,'cat')]),[1,3]);
for(let i=0;i<6;i++)ids([]);
assert.deepEqual(ids([obj(.15)]),[4]);
assert.equal(tracker.totals.get('dog').peak,2);

(async()=>{
  const browser=await chromium.launch({channel:'chrome',args:[
    '--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream'
  ]});
  try{
    const p=await browser.newPage({viewport:{width:1320,height:960}});
    p.setDefaultTimeout(90000);
    const errors=[];
    p.on('pageerror',e=>errors.push(e.message));
    await p.addInitScript(()=>{
      window.requests=0;
      const api=navigator.mediaDevices;
      const get=api.getUserMedia.bind(api);
      api.getUserMedia=async options=>{
        window.requests++;
        window.testStream=await get(options);
        return window.testStream;
      };
    });
    await p.goto((process.env.LAB_URL||'http://127.0.0.1:5050')+'/detect');
    const waitFrames=n=>p.waitForFunction(n=>Number(document.querySelector('#frames').textContent)>=n,n);
    const waitState=s=>p.waitForFunction(s=>document.querySelector('#state').textContent===s,s);
    const pauseResume=async()=>{
      await p.click('#pause');
      await waitState('Paused');
      const n=Number(await p.innerText('#frames'));
      await p.waitForTimeout(250);
      assert.equal(Number(await p.innerText('#frames')),n);
      await p.click('#pause');
      await waitFrames(n+2);
    };
    await p.click('#camera');
    assert.equal(await p.evaluate(()=>window.requests),0);
    await p.click('#start');
    await waitFrames(5);
    await pauseResume();
    assert.ok(Number(await p.innerText('#fps'))>0);
    console.log('Simulated camera',await p.innerText('#fps'),'FPS');
    await p.click('#stop');
    assert.equal(await p.evaluate(()=>window.testStream.getVideoTracks()[0].readyState),'ended');
    assert.ok(await p.isHidden('#screen'));
    const file=process.argv[2];
    if(file){
      await p.setInputFiles('#file',file);
      await p.click('#start');
      await waitState('Complete');
      const count=Number(await p.innerText('#count'));
      assert.ok(count>0);
      console.log('Image',await p.innerText('#objects'));
      if(process.argv.includes('--capture'))await p.screenshot({path:'detection.png',fullPage:true});
      for(const format of ['csv','json']){
        const [download]=await Promise.all([p.waitForEvent('download'),p.click('#'+format)]);
        const text=await fs.readFile(await download.path(),'utf8');
        assert.ok(!text.includes(path.basename(file)));
        if(format==='json')assert.equal(JSON.parse(text).frames,1);
        else assert.match(text,/^category,last_frame/);
      }
      await p.locator('#threshold').press('End');
      await p.waitForTimeout(350);
      await waitState('Complete');
      assert.equal(await p.innerText('#value'),'95%');
      await p.click('#stop');
      await p.locator('#threshold').fill('35');
      // Build a short local video of the test photograph, never a camera stream.
      await p.setInputFiles('#file',file);
      await p.evaluate(async()=>{
        const src=document.querySelector('#file');
        const img=await createImageBitmap(file);
        const c=document.createElement('canvas');
        c.width=640;c.height=480;
        const ctx=c.getContext('2d');
        const media=c.captureStream(12);
        const rec=new MediaRecorder(media,{mimeType:'video/webm'});
        const chunks=[];
        rec.ondataavailable=e=>chunks.push(e.data);
        const ready=new Promise(resolve=>rec.onstop=resolve);
        rec.start();
        for(let i=0;i<36;i++){
          ctx.drawImage(img,0,0,c.width,c.height);
          await new Promise(resolve=>setTimeout(resolve,83));
        }
        rec.stop();await ready;
        media.getTracks().forEach(t=>t.stop());
        const files=new DataTransfer();
        files.items.add(new File(chunks,'clip.webm',{type:'video/webm'}));
        src.files=files.files;
        src.dispatchEvent(new Event('change'));
      });
      await p.click('#start');
      await waitFrames(4);
      await pauseResume();
      if(process.argv.includes('--capture'))await p.screenshot({path:'detection-video.png',fullPage:true});
      await waitState('Complete');
      console.log('Video frames',await p.innerText('#frames'),await p.innerText('#rows'));
      assert.ok(Number(await p.innerText('#count'))>0);
      await p.setViewportSize({width:390,height:844});
      assert.ok(await p.evaluate(()=>document.body.scrollWidth<=390));
    }
    assert.deepEqual(errors,[]);
    console.log('Detection browser checks passed');
  }finally{await browser.close()}
})();
