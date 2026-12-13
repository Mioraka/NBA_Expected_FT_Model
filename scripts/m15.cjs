const held = new Set([201935,202710,1629029,201142,201939,1641705,1628983,2544,1630567]);

// Starting year identifies the final season of the expanding window.
// M1.5 blend only. Both components have 15 slopes before the technique columns.
// The pooled component replaces seasonal net passing with log volume.
function groupWeight(j,pooled,weights) {
  if (j<5) return weights.zones;
  if (j<11) return weights.plays;
  if (j===14 && pooled) return 1;
  return j<15 ? weights.tracking : weights.actions;
}

function predict(rows, year, fold, spec, weights) {
  const first = spec.startsWith('m14') ? year : 2022;
  const seasons = year - first + 1;
  const train = [], test = [];
  for (const row of rows) {
    const {y,id,x,f,gp,min} = row;
    if (y < first || y > year) continue;
    const selected = fold < 0 ? held.has(id) : !held.has(id) && id % 5 === fold;
    if (selected && y !== year) continue;
    if (!selected && held.has(id)) continue;
    const v = Array(seasons).fill(0);
    v[y-first] = 1;
    v.push(...x.slice(1,14));
    if (spec.includes('minute')) v.push(x[14]*36/min);
    else if (spec.includes('attempt')) v.push(x[14]*15*gp/f);
    else if (spec.includes('saturate')) v.push(0.2*Math.tanh(x[14]/0.2));
    else if (!spec.includes('omit')) v.push(x[14]);
    if (spec.includes('curve')) v.push(x[12]**2);
    if (spec.includes('volume')) v.push(Math.log(f/gp/15));
    if (row.extra) v.push(...row.extra);
    (selected ? test : train).push({...row,v});
  }
  const b = train[0].v.map((_,i)=>i<seasons ? -1.5 : 0);
  const n = b.length;
  function expected(r) {
    let h = 0;
    for (let i=0;i<n;i++) h += b[i]*r.v[i];
    return r.f*Math.exp(h);
  }
  // Damped Newton updates for penalized Poisson regression.
  for (let step=0;step<60;step++) {
    const H = b.map((_,i)=>{
      const a = new Float64Array(n+1);
      const weight = weights ? groupWeight(i-seasons, spec.includes('volume'), weights)
                             : (spec.includes('zone') && i<seasons+5 ? 4 : 1);
      const penalty = i<seasons ? 0 : 10*seasons*weight;
      a[i]=penalty;
      a[n]=penalty*b[i];
      return a;
    });
    for (const r of train) {
      const m=expected(r);
      for(let i=0;i<n;i++){
        const a=H[i], t=r.v[i];
        for(let j=0;j<n;j++) a[j]+=t*r.v[j]*m;
        a[n]+=t*(m-r.Y);
      }
    }
    // The penalized Hessian is positive definite with every season represented.
    for(let i=0;i<n;i++){
      const diag=H[i][i];
      if(!(diag>0)) throw Error('Missing training season or invalid design');
      for(let j=i;j<=n;j++) H[i][j]/=diag;
      for(let k=0;k<n;k++) if(k!==i){
        const d=H[k][i];
        for(let j=i;j<=n;j++) H[k][j]-=d*H[i][j];
      }
    }
    const size=Math.max(...H.map(a=>Math.abs(a[n])));
    for(let i=0;i<n;i++) b[i]-=H[i][n]/Math.max(1,size);
    if(size<1e-9) return test.map(r=>({id:r.id,year,gp:r.gp,actual:r.Y,expected:expected(r),high:r.gp>=15&&r.f/r.gp>=15}));
  }
  throw Error('Fit did not converge');
}

function metrics(a) {
  const e=a.map(r=>Math.abs(r.actual-r.expected));
  const mean=v=>v.reduce((s,t)=>s+t,0)/v.length;
  return [mean(e),Math.sqrt(mean(e.map(x=>x*x))),mean(e.filter((_,i)=>a[i].high))];
}

function evaluate(rows,spec,years) {
  return years.flatMap(y=>[0,1,2,3,4].flatMap(k=>predict(rows,y,k,spec)));
}

function m15(rows,year,fold,weights) {
  const local=predict(rows,year,fold,'m14_curve',weights);
  const pooled=predict(rows,year,fold,'omit_curve_volume',weights);
  return local.map((r,i)=>{
    if(r.id!==pooled[i].id) throw Error('Unmatched profiles');
    return {...r,expected:0.75*r.expected+0.25*pooled[i].expected};
  });
}

function main(rows,args) {
  const years=[2023,2024,2025,2026];
  const keys=new Set();
  for (const r of rows) {
    const key=r.id+'-'+r.y;
    if(keys.has(key)||r.x.length!==15||!r.x.every(Number.isFinite)||
       !(r.gp>0&&r.f>0&&Number.isFinite(r.Y)&&r.Y>=0)) throw Error('Invalid row '+key);
    keys.add(key);
  }
  if(args.includes('--validate')){
    console.log('period,model,n,high_n,mae,rmse,high_mae');
    const fmt=(label,name,a)=>console.log([label,name,a.length,a.filter(r=>r.high).length,...metrics(a)].join(','));
    const names=['m14','m15'];
    if(args.includes('--audit')) names.push('pool','omit','minute','attempt','saturate','curve','volume','zone','m14_curve','omit_curve_volume');
    for(const name of names){
      const a=name==='m15'?years.flatMap(y=>[0,1,2,3,4].flatMap(k=>m15(rows,y,k))):evaluate(rows,name,years);
      for(const y of years) fmt(y,name,a.filter(r=>r.year===y));
      fmt('development',name,a.filter(r=>r.year<2026));
      fmt('all',name,a);
    }
    return;
  }
  console.log('year,player_id,gp,actual,m14,m15,actual_pg,m15_pg,ratio_m15');
  for(const y of years){
    const old=new Map(predict(rows,y,-1,'m14').map(r=>[r.id,r.expected]));
    for(const r of m15(rows,y,-1)){
      console.log([y,r.id,r.gp,r.actual,old.get(r.id),r.expected,r.actual/r.gp,r.expected/r.gp,r.actual/r.expected].join(','));
    }
  }
}

module.exports = {m15,metrics};
if (require.main === module) main(JSON.parse(require('node:fs').readFileSync(0,'utf8')),process.argv.slice(2));
