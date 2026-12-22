const $=id=>document.getElementById(id), pad=$('pad'), ctx=pad.getContext('2d'), heat=$('heat').getContext('2d');
let seq=0, index=0, mistake=0, drawing=false, sample=false;
function reset(){
  seq++; sample=false; overlay=null;
  for(const c of [ctx,heat])c.clearRect(0,0,320,320);
  $('result').textContent='Draw a digit';
  $('bars').replaceChildren();$('source').textContent='Use the full height of the canvas.';
}
$('clear').onclick=reset;
function point(e){
  const b=pad.getBoundingClientRect();
  return [(e.clientX-b.left)*320/b.width,(e.clientY-b.top)*320/b.height];
}
pad.onpointerdown=e=>{
  if(sample)reset();
  seq++;drawing=true;pad.setPointerCapture(e.pointerId);
  ctx.lineWidth=36;ctx.lineCap=ctx.lineJoin='round';ctx.strokeStyle='white';
  ctx.beginPath();ctx.moveTo(...point(e));ctx.lineTo(...point(e));ctx.stroke();
};
pad.onpointermove=e=>{if(drawing){ctx.lineTo(...point(e));ctx.stroke()}};
pad.onpointercancel=()=>drawing=false;
pad.onpointerup=()=>{
  if(!drawing)return;drawing=false;
  const data=ctx.getImageData(0,0,320,320).data;
  let l=320,t=320,r=0,b=0;
  for(let i=0;i<320*320;i++)if(data[i*4+3]){
    const x=i%320,y=Math.floor(i/320);l=Math.min(l,x);r=Math.max(r,x);t=Math.min(t,y);b=Math.max(b,y);
  }
  if(r<l||b<t)return reset();
  const c=document.createElement('canvas');c.width=c.height=8;
  const mini=c.getContext('2d'),w=Math.min(7,Math.max(2,8*(r-l+1)/(b-t+1)));
  mini.imageSmoothingQuality='high';mini.drawImage(pad,l,t,r-l+1,b-t+1,(8-w)/2,0,w,8);
  const d=mini.getImageData(0,0,8,8).data;
  predict(Array.from({length:8},(_,y)=>Array.from({length:8},(_,x)=>d[4*(y*8+x)+3]/255)));
};
function paint(c,pixels,map){
  pixels.forEach((row,y)=>row.forEach((v,x)=>{
    const h=map?.[y][x]||0;
    c.fillStyle='rgba(255,255,255,'+v+')';c.fillRect(x*40,y*40,40,40);
    if(map){c.fillStyle='hsla('+(230+180*h)+',90%,'+(20+55*h)+'%,'+(Number($("opacity").value)/100)*(.35+.4*h)+')';c.fillRect(x*40,y*40,40,40)}
  }));
}
async function predict(pixels){
  const id=++seq;
  try{
    const res=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({pixels})});
    if(!res.ok)throw Error();
    const {scores,heat:map}=await res.json();
    if(id!==seq)return;
    const order=Object.entries(scores).sort((a,b)=>b[1]-a[1]);
    $('result').textContent='Digit '+order[0][0];
    $('bars').innerHTML=order.map(([digit,p])=>'<div class="row">'+digit+'<div class="track"><div style="width:'+100*p+'%"></div></div>'+ (100*p).toFixed(1)+'%</div>').join('');
    overlay={pixels,map};renderOverlay();
  }catch{if(id===seq){reset();$('result').textContent='Try drawing again'}}
}
async function load(errors=false){
  reset();const id=seq;
  try {const item=await fetch('/sample/'+(errors?(mistake++) + '?errors':index++)).then(r=>r.json());
  if(id!==seq)return;
  sample=true;paint(ctx,item.pixels);$('source').textContent='Test image '+item.id+' · True digit '+item.label;
  await predict(item.pixels);}catch{if(id===seq)$("source").textContent="Sample unavailable. Try again."}
}
$('next').onclick=()=>load();$('errors').onclick=()=>load(true);
fetch('/metrics').then(r=>r.json()).then(m=>{
  $('stats').innerHTML=[['CNN accuracy',(100*m.correct/m.test).toFixed(2)+'%'],['Logistic regression',(100*m.baseline).toFixed(2)+'%'],['Training images',m.train],['Correct predictions',m.correct+' / '+m.test]].map(([k,v])=>'<div>'+k+'<strong>'+v+'</strong></div>').join('');
  $('matrix').innerHTML='<table><tr><th></th>'+m.matrix.map((_,i)=>'<th>'+i+'</th>').join('')+'</tr>'+m.matrix.map((row,i)=>'<tr><th>'+i+'</th>'+row.map((v,j)=>'<td class="'+(i===j?'ok':v?'miss':'')+'">'+v+'</td>').join('')+'</tr>').join('')+'</table>';
}).catch(()=>document.getElementById("stats").textContent="Results unavailable.");
let overlay=null;
function renderOverlay(){
  if(!overlay)return;
  heat.clearRect(0,0,320,320);
  paint(heat,overlay.pixels,overlay.map);
}
$('opacity').oninput=renderOverlay;
fetch('/system').then(r=>r.json()).then(info=>{
  $('device').textContent='LOCAL · '+info.device.toUpperCase();
  $('runtime').textContent=[
    'PyTorch '+info.torch,
    'Inference on '+info.device.toUpperCase(),
    info.gpu ? info.gpu+' · '+(info.vram_bytes/2**30).toFixed(1)+' GiB' :
      info.cuda_build ? 'CUDA unavailable' : 'CPU-only build'
  ].join('  ·  ');
}).catch(()=>{
  $('device').textContent='LOCAL';
  $('runtime').textContent='Runtime information unavailable.';
});
load();
