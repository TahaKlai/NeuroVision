'use strict';
const $ = id => document.getElementById(id);
const names = {custom:'Custom CNN', resnet18:'ResNet18', mobilenet_v3_small:'MobileNetV3 Small'};
const percent = n => (n*100).toFixed(2)+'%';
const confidence = n => n<0.001 ? '&lt;0.1%' : n>0.999 ? '&gt;99.9%' : (100*n).toFixed(1)+'%';
let reports = {}, file, url, results = [], busy = false, revision = 0;

function message(value, error=false) {
  $('status').textContent=value;
  $('status').classList.toggle('error',error);
}
function refresh() {
  const key = $('model').value;
  const available = key==='all' ? Object.keys(reports).length===3 : !!reports[key];
  $('analyze').disabled=busy || !file || !available;
  if(!available) message('Checkpoints unavailable. Train the selected models in runs/cifar.',true);
  else if(!busy) message(file ? 'Ready for local inference.' : 'Choose a photograph to get started.');
}
async function choose(input) {
  if(!input || busy) return;
  const current=++revision;
  results=[];
  render();
  file=null;
  $('analyze').disabled=true;
  $('preview').hidden=true;
  $('drop').querySelector('svg').style.display='';
  $('filename').textContent='Choose or drop a photo';
  if(url) URL.revokeObjectURL(url);
  if(!['image/jpeg','image/png','image/webp'].includes(input.type) || input.size>=6*1024*1024)
    return message('Use a JPEG, PNG or WebP smaller than 6 MiB.',true);
  url=URL.createObjectURL(input);
  $('preview').src=url;
  try {
    await $('preview').decode();
    if(current!==revision) return;
    if($('preview').naturalWidth*$('preview').naturalHeight>16000000)
      return message('The maximum resolution is 16 megapixels.',true);
    file=input;
    $('preview').hidden=false;
    $('drop').querySelector('svg').style.display='none';
    $('filename').textContent=input.name;
    refresh();
  } catch {
    if(current===revision) message('This image could not be decoded.',true);
  }
}
$('file').onchange=e=>choose(e.target.files[0]);
$('drop').ondragover=e=>{e.preventDefault();$('drop').classList.add('over')};
$('drop').ondragleave=()=>$('drop').classList.remove('over');
$('drop').ondrop=e=>{
  e.preventDefault();
  $('drop').classList.remove('over');
  choose(e.dataTransfer.files[0]);
};
$('model').onchange=()=>{results=[];render();refresh()};
$('opacity').oninput=render;
$('analyze').onclick=async()=>{
  busy=true;
  $('file').disabled=$('model').disabled=$('analyze').disabled=true;
  message('Running the selected models and computing activation maps…');
  const body=new FormData();
  body.append('image',file);
  body.append('model',$('model').value);
  try {
    const response=await fetch('/api/classify',{method:'POST',body});
    if(response.status===413) throw Error('Upload too large. Choose a smaller image.');
    const data=await response.json();
    if(!response.ok) throw Error(data.error || 'Inference failed.');
    results=data.results;
    render();
    message('Analysis complete · '+results.length+' model'+(results.length===1?'':'s')+' · Image processed locally');
  } catch(error) {
    message(error.message,true);
  } finally {
    busy=false;
    $('file').disabled=$('model').disabled=$('analyze').disabled=false;
  }
};

function paint(canvas, heat) {
  const ctx=canvas.getContext('2d');
  ctx.drawImage($('preview'),0,0,320,320);
  const map=document.createElement('canvas');
  map.width=map.height=heat.length;
  const brush=map.getContext('2d');
  heat.forEach((row,y)=>row.forEach((v,x)=>{
    brush.fillStyle='hsl('+(230-210*v)+' 98% 56%)';
    brush.fillRect(x,y,1,1);
  }));
  ctx.globalAlpha=heat.some(row=>row.some(v=>v>0)) ? Number($('opacity').value)/100 : 0;
  ctx.drawImage(map,0,0,320,320);
}
function render() {
  $('results').replaceChildren();
  results.forEach(item=>{
    const card=document.createElement('section');
    const winner=item.top[0];
    card.innerHTML='<h2>'+names[item.name]+'<small>'+item.device.toUpperCase()+'</small></h2>'+
      '<canvas width="320" height="320" aria-label="Grad-CAM overlay"></canvas>'+
      '<div class="winner"><strong>'+winner.label+'</strong><small>'+item.latency_ms.toFixed(2)+' ms</small></div>'+
      '<div>'+item.top.map(p=>'<div class="row">'+p.label+'<div class="track"><div style="width:'+
        p.score*100+'%"></div></div><span>'+confidence(p.score)+'</span></div>').join('')+'</div>';
    $('results').append(card);
    paint(card.querySelector('canvas'),item.heat);
    if(!item.heat.some(row=>row.some(v=>v>0))){
      const note=document.createElement('p');
      note.textContent='No positive Grad-CAM signal at this layer.';
      card.append(note);
    }
  });
}
function curves() {
  $('curves').replaceChildren();
  const metric=$('measure').value;
  const fields=['train_'+metric,'validation_'+metric];
  const all=Object.values(reports).flatMap(r=>r.history.flatMap(row=>fields.map(f=>row[f])));
  const max=metric==='loss'?Math.ceil(Math.max(...all)*10)/10:1;
  for(const [key,r] of Object.entries(reports)){
    const fig=document.createElement('figure');
    fig.innerHTML='<figcaption>'+names[key]+' · best epoch '+r.best_epoch+'</figcaption>'+
      '<canvas width="620" height="340" aria-label="Training and validation '+metric+'"></canvas>';
    $('curves').append(fig);
    const c=fig.querySelector('canvas').getContext('2d');
    c.font='21px system-ui';
    c.fillStyle='#a3b4cc';
    for(let i=0;i<=4;i++){
      const y=28+i*65;
      c.fillText((max*(1-i/4)).toFixed(2),6,y+7);
      c.fillRect(72,y,520,1);
    }
    const x=i=>78+i*506/Math.max(r.history.length-1,1);
    r.history.forEach((row,i)=>c.fillText(row.epoch,x(i)-5,321));
    fields.forEach((field,j)=>{
      c.lineWidth=4;
      c.strokeStyle=j?'#8faaff':'#61e6c2';
      c.beginPath();
      r.history.forEach((row,i)=>c.lineTo(x(i),288-row[field]/max*260));
      c.stroke();
      c.fillStyle=c.strokeStyle;
      r.history.forEach((row,i)=>c.fillRect(x(i)-4,284-row[field]/max*260,8,8));
    });
  }
}
function study(classes) {
  $('study').hidden=false;
  $('metrics').innerHTML='<tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>Macro F1</th><th>Parameters</th><th>Weights</th></tr>';
  for(const [key,r] of Object.entries(reports)){
    const macro=r.scores['macro avg'];
    const cells=[names[key],...[r.scores.accuracy,macro.precision,macro.recall,macro['f1-score']].map(percent),
      r.parameters.toLocaleString('en-US'),(r.checkpoint_bytes/2**20).toFixed(2)+' MiB'];
    $('metrics').insertAdjacentHTML('beforeend','<tr>'+cells.map(v=>'<td>'+v+'</td>').join('')+'</tr>');
    $('matrices').insertAdjacentHTML('beforeend','<h3>'+names[key]+'</h3><table><tr><th></th>'+
      classes.map(label=>'<th>'+label+'</th>').join('')+'</tr>'+
      r.matrix.map((row,i)=>'<tr><th>'+classes[i]+'</th>'+row.map((v,j)=>
        '<td class="'+(i===j?'ok':v>=50?'miss':'')+'">'+v+'</td>').join('')+'</tr>').join('')+'</table>');
  }
  curves();
}
$('measure').onchange=curves;
fetch('/api/models').then(r=>r.json()).then(data=>{
  reports=Object.fromEntries(Object.keys(names).filter(k=>data.reports[k]).map(k=>[k,data.reports[k]]));
  if(Object.keys(reports).length) study(data.classes);
  refresh();
}).catch(()=>message('Could not read the local experiment reports.',true));
