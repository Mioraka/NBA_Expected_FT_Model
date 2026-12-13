const {m15,metrics} = require('./m15.cjs');
function family(t) {
  if (/tip |putback/.test(t)) return 'second';
  if (/dunk/.test(t)) return t.includes('driving')?'driveDunk':'dunk';
  if (/layup/.test(t)) return t.includes('driving')?'driveLayup':'layup';
  if (/floating/.test(t)) return 'floater';
  if (/hook/.test(t)) return 'hook';
  if (/fadeaway|turnaround/.test(t)) return 'fade';
  if (/step back/.test(t)) return 'step';
  if (/pull-?up/.test(t)) return 'pull';
  return 'jump';
}
function profiles(rows,counts,mode) {
  // Derive the vocabulary from the historical seed year only.
  const key=(label)=>{
    const [t,z]=label.split('|');
    return mode==='individual'?t:mode==='cross'?family(t)+'|'+z:family(t);
  };
  const names=[...new Set(Object.values(counts[2022]).flatMap(obj=>Object.keys(obj).map(key)))].sort();
  return rows.filter(r=>counts[r.y]).map(r=>{
    const shots=counts[r.y][r.id];
    const total=Object.values(shots).reduce((a,b)=>a+b,0);
    if(!total || (r.zone_fga!==undefined && total!==r.zone_fga)) throw Error('Shot count mismatch '+r.id+' '+r.y);
    const extra=Array(names.length+1).fill(0);
    for(const [label,n] of Object.entries(shots)) extra[names.indexOf(key(label))+1]+=n/total;
    return {...r,extra:mode==='baseline'?[]:extra};
  });
}

function run({rows,counts},args) {
  const years=Object.keys(counts).map(Number).sort((a,b)=>a-b);
  if(years.length<2 || years.some((y,i)=>y!==2022+i)) throw Error('Need consecutive seasons from 2022');
  const modes=['baseline','individual'];
  if(args.includes('--tuned')) modes.push('tuned');
  if(args.includes('--audit')) modes.push('group','cross');
  if(args.includes('--players')) console.log('model,year,id,gp,actual,expected,expected_pg,ratio');
  else console.log('model,period,n,high_n,mae,rmse,high_mae');
  for(const mode of modes){
    const weights=mode==='tuned'?{zones:1/64,plays:1,tracking:1/64,actions:1/16}:undefined;
    const data=profiles(rows,counts,weights?'individual':mode);
    const results=[];
    const report=(y,a)=>console.log([mode,y,a.length,a.filter(r=>r.high).length,...metrics(a)].join(','));
    for(const y of years.slice(1)){
      if(args.includes('--players')){
        for(const r of m15(data,y,-1,weights)) console.log([mode,y,r.id,r.gp,r.actual,r.expected,r.expected/r.gp,r.actual/r.expected].join(','));
      } else {
        const a=[0,1,2,3,4].flatMap(k=>m15(data,y,k,weights));
        report(y,a);
        results.push(...a);
      }
    }
    if(results.length) report('combined',results);
  }
}
run(JSON.parse(require('node:fs').readFileSync(0,'utf8')),process.argv.slice(2));
