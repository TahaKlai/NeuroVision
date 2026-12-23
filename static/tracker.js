// All tracking state belongs to the current browser session.
function overlap(a,b) {
  const area=r=>(r[2]-r[0])*(r[3]-r[1]);
  const intersection=[0,1].map(i=>Math.max(0,Math.min(a[i+2],b[i+2])-Math.max(a[i],b[i])));
  const common=intersection[0]*intersection[1];
  return common/(area(a)+area(b)-common);
}

class Tracker {
  constructor() {
    this.next=1;
    this.active=[];
    this.totals=new Map();
  }
  update(objects) {
    const pairs=[];
    for(const track of this.active){
      track.missed++;
      const expected=track.box.map((x,i)=>x+track.velocity[i%2]*Math.min(track.missed,3));
      objects.forEach((obj,index)=>{
        if(obj.label!==track.label)return;
        const score=Math.max(overlap(expected,obj.box),overlap(track.box,obj.box));
        if(score>=0.25)pairs.push({score,index,track});
      });
    }
    const matches=new Map();
    const used=new Set();
    for(const {index,track} of pairs.sort((a,b)=>b.score-a.score)){
      if(!used.has(track) && !matches.has(index)){
        used.add(track);
        matches.set(index,track);
      }
    }
    for(const row of this.totals.values())row.current=0;
    const visible=objects.map((obj,i)=>{
      const {label,box}=obj;
      if(!this.totals.has(label))this.totals.set(label,{label,current:0,peak:0,tracks:0,observations:0});
      const row=this.totals.get(label);
      let t=matches.get(i);
      if(!t){
        t={id:this.next++,label,velocity:[0,0]};
        this.active.push(t);
        row.tracks++;
      }else{
        t.velocity=[0,1].map(j=>(box[j]+box[j+2]-t.box[j]-t.box[j+2])/(2*t.missed));
      }
      t.box=box;
      t.missed=0;
      row.observations++;
      row.peak=Math.max(row.peak,++row.current);
      return {...obj,id:t.id};
    });
    this.active=this.active.filter(t=>t.missed<=5);
    return visible;
  }
}
if(typeof module!=='undefined')module.exports=Tracker;
