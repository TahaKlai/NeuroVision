'use strict';
const $=id=>document.getElementById(id);
const video=$('video'), screenCanvas=$('screen'), pen=screenCanvas.getContext('2d');
const frame=document.createElement('canvas'), brush=frame.getContext('2d');
const palette=['#60efc8','#ffca73','#90b7ff','#ff9bc0','#deacff'];
let mode='', file, url, stream, run=0, controller, phase='Idle', tracker, stats;
let previous=0, intervals=[], recheck;

function message(text,error=false){
  $('message').textContent=text;
  $('message').classList.toggle('error',error);
}
function state(value){
  phase=value;
  $('state').textContent=value;
  const locked=['Starting','Running','Paused'].includes(value);
  $('start').disabled=!mode || locked;
  $('pause').disabled=mode==='image'||!['Running','Paused'].includes(value);
  $('pause').textContent=value==='Paused'?'Resume':'Pause';
  $('stop').disabled=!locked && screenCanvas.hidden;
  $('file').disabled=$('camera').disabled=locked;
}
function cleanup(){
  run++;
  waiting=false;
  clearTimeout(recheck);
  controller?.abort();
  video.pause();
  stream?.getTracks().forEach(t=>t.stop());
  stream=null;
  video.srcObject=null;
  video.removeAttribute('src');
  video.load();
  if(url)URL.revokeObjectURL(url);
  url=null;
  frame.width=0;
}
function clearFrame(){
  screenCanvas.hidden=true;
  screenCanvas.width=0;
  $('empty').hidden=false;
  $('objects').textContent='No analyzed frame yet.';
  $('classes').textContent='0 classes';
  for(const id of ['count','fps','latency'])$(id).textContent='—';
}
function reset(){
  tracker=new Tracker();
  stats={source:mode,model:'YOLOX-Nano',frames:0,totalInferenceMs:0,thresholds:[]};
  previous=0;
  intervals=[];
  clearFrame();
  $('rows').replaceChildren();
  $('frames').textContent='0';
  $('csv').disabled=$('json').disabled=true;
}
function stop(){
  cleanup();
  clearFrame();
  state('Stopped');
  message('Source stopped. Session statistics remain available.');
}
function fail(error){
  stop();
  state('Error');
  message(error.message||'Unable to read the source.',true);
}
function choose(kind,selected){
  cleanup();
  file=selected;
  mode=kind;
  reset();
  $('source').textContent=file?.name || 'Local webcam';
  $('camera').setAttribute('aria-pressed',String(mode==='webcam'));
  $('file').parentElement.classList.toggle('selected',!!file);
  state('Ready');
  message(file?'Press Start to analyze this file.':'Press Start to request camera access.');
}
$('file').onchange=()=>{
  const selected=$('file').files[0];
  $('file').value='';
  if(!selected)return;
  if(!/^(image\/(jpeg|png|webp)|video\/)/.test(selected.type)){
    message('Select a JPEG, PNG, WebP or browser-compatible video.',true);
    return;
  }
  choose(selected.type.startsWith('video/')?'video':'image',selected);
};
$('camera').onclick=()=>choose('webcam');
$('stop').onclick=stop;
window.addEventListener('pagehide',stop);

function capture(source,w,h){
  if(!w||!h)throw Error('Empty frame.');
  const scale=Math.min(1,1120/Math.max(w,h));
  frame.width=Math.max(1,Math.round(w*scale));
  frame.height=Math.max(1,Math.round(h*scale));
  brush.drawImage(source,0,0,frame.width,frame.height);
}
function paint(visible){
  const w=screenCanvas.width=frame.width, h=screenCanvas.height=frame.height;
  pen.drawImage(frame,0,0);
  const font=Math.max(11,Math.round(w/52));
  pen.font='600 '+font+'px system-ui';
  pen.lineWidth=Math.max(2,w/320);
  for(const {box,label,id,score} of visible){
    const [left,top,right,bottom]=box;
    const x=left*w,y=top*h;
    const tag='#'+id+'  '+label+'  '+Math.round(score*100)+'%';
    const width=pen.measureText(tag).width+14, height=font+12;
    const tx=Math.max(0,Math.min(w-width,x)), ty=y>height?y-height:y;
    pen.fillStyle=pen.strokeStyle=palette[(id-1)%palette.length];
    pen.strokeRect(x,y,(right-left)*w,(bottom-top)*h);
    pen.fillRect(tx,ty,width,height);
    pen.fillStyle='#081324';
    pen.fillText(tag,tx+7,ty+font+4);
  }
  screenCanvas.hidden=false;
  $('empty').hidden=true;
}
function update(data,threshold){
  const visible=tracker.update(data.objects);
  const now=performance.now();
  if(previous && mode!=='image'){
    intervals.push(now-previous);
    if(intervals.length>20)intervals.shift();
    $('fps').textContent=(1000*intervals.length/intervals.reduce((a,b)=>a+b,0)).toFixed(1);
  }
  previous=now;
  stats.frames++;
  stats.totalInferenceMs+=data.inference_ms;
  if(stats.thresholds.at(-1)?.value!==threshold)stats.thresholds.push({frame:stats.frames,value:threshold});
  $('count').textContent=visible.length;
  $('latency').textContent=data.inference_ms.toFixed(1)+' ms';
  $('frames').textContent=stats.frames;
  $('csv').disabled=$('json').disabled=false;
  const rows=[...tracker.totals.values()].sort((a,b)=>b.current-a.current||a.label.localeCompare(b.label));
  const current=rows.filter(r=>r.current);
  $('classes').textContent=current.length+(current.length===1?' class':' classes');
  $('objects').replaceChildren();
  if(!visible.length)$('objects').textContent='No objects above threshold.';
  for(const row of current){
    const el=document.createElement('div');
    el.className='category';
    const ids=visible.filter(o=>o.label===row.label).map(o=>'#'+o.id).join(' ');
    el.innerHTML='<div>'+row.label+'</div><b>'+row.current+'</b><span>'+ids+'</span>';
    $('objects').append(el);
  }
  $('rows').innerHTML=rows.map(row=>'<tr>'+[row.label,row.current,row.peak,row.tracks,row.observations]
    .map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('');
  paint(visible);
}
async function analyze(token){
  try{
    if(token!==run)return;
    if(mode!=='image'){
      if(video.ended){
        finishVideo();
        return;
      }
      if(video.readyState<2){
        setTimeout(()=>analyze(token),40);
        return;
      }
      capture(video,video.videoWidth,video.videoHeight);
    }
    waiting=true;
    const blob=await new Promise(resolve=>frame.toBlob(resolve,'image/jpeg',0.89));
    if(token!==run)return;
    if(!blob)throw Error('Could not encode this frame.');
    const threshold=Number($('threshold').value)/100;
    controller=new AbortController();
    const res=await fetch('/api/detect?threshold='+threshold,{method:'POST',body:blob,signal:controller.signal});
    const data=await res.json();
    if(token!==run)return;
    if(!res.ok)throw Error(data.error||'Detection failed.');
    waiting=false;
    update(data,threshold);
    if(mode==='image'){
      cleanup();
      state('Complete');
      message('Adjust the threshold to analyze the image again.');
    }else{
      message('Tracking locally. Only analyzed frames are displayed.');
      if(video.requestVideoFrameCallback && !video.ended){
        video.requestVideoFrameCallback(()=>analyze(token));
      }else requestAnimationFrame(()=>analyze(token));
    }
  }catch(error){if(token===run)fail(error)}
}
async function start(){
  cleanup();
  const token=run;
  reset();
  state('Starting');
  message('Loading the local detector…');
  try{
    controller=new AbortController();
    const response=await fetch('/api/detect/ready',{method:'POST',signal:controller.signal});
    const info=await response.json();
    if(token!==run)return;
    if(!response.ok)throw Error(info.error || 'Detector unavailable.');
    message('Preparing the first frame…');
    if(mode==='image'){
      const image=await createImageBitmap(file);
      try{
        if(token!==run)return;
        if(image.width*image.height>24000000)throw Error('Choose an image up to 24 megapixels.');
        capture(image,image.width,image.height);
      }finally{image.close()}
    }else{
      if(mode==='webcam'){
        const media=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:960}},audio:false});
        if(token!==run){media.getTracks().forEach(t=>t.stop());return}
        stream=media;
        video.srcObject=media;
        media.getVideoTracks()[0].onended=()=>{if(stream===media)stop()};
      }else{
        url=URL.createObjectURL(file);
        video.src=url;
      }
      await video.play();
      if(token!==run)return;
    }
    state('Running');
    analyze(token);
  }catch(error){if(token===run)fail(error)}
}
video.onerror=()=>{
  if(mode==='video'&&url&&video.error)fail(Error('This browser cannot play the video. Try WebM or MP4.'));
};
video.onended=()=>{
  if(phase==='Running'&&mode==='video'&&video.ended){
    // Let any pending inference finish before closing a short clip.
    if(!waiting)finishVideo();
  }
};
function finishVideo(){
  cleanup();
  state('Complete');
  message('Playback finished. Export the statistics or start again.');
}
let waiting=false;
$('start').onclick=start;
$('pause').onclick=async()=>{
  if(phase==='Running'){
    run++;
    waiting=false;
    controller?.abort();
    video.pause();
    stream?.getTracks().forEach(t=>t.enabled=false);
    state('Paused');
    message('Paused. Stop releases the camera.');
  }else if(phase==='Paused'){
    const token=++run;
    stream?.getTracks().forEach(t=>t.enabled=true);
    state('Starting');
    try{
      await video.play();
      if(token===run){previous=0;intervals=[];state('Running');analyze(token)}
    }catch(error){if(token===run)fail(error)}
  }
};
$('threshold').oninput=()=>{
  $('value').textContent=$('threshold').value+'%';
  if(mode==='image'&&phase==='Complete'){
    clearTimeout(recheck);
    recheck=setTimeout(start,240);
  }
};
function save(format){
  const categories=[...tracker.totals.values()];
  const report={...stats,meanInferenceMs:stats.totalInferenceMs/stats.frames,categories};
  const csv=['category,last_frame,peak,track_ids,observations,frames,mean_inference_ms',
    ...(categories.length?categories:[{label:'',current:0,peak:0,tracks:0,observations:0}])
    .map(r=>[r.label,r.current,r.peak,r.tracks,r.observations,stats.frames,report.meanInferenceMs].join(','))].join('\r\n');
  const text=format==='csv'?csv:JSON.stringify(report,null,2);
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([text],{type:format==='csv'?'text/csv':'application/json'}));
  a.download='neurovision-detection.'+format;
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
$('csv').onclick=()=>save('csv');
$('json').onclick=()=>save('json');
