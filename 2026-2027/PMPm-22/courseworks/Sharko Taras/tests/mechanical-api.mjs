import assert from 'node:assert/strict';

const base = process.env.COURSEWORK_API_URL || 'http://127.0.0.1:5187';
const defaults = { mass:1, stiffness:12, damping:0.35, displacement:0.15, duration:10, step:0.01, forceAmplitude:0, frequency:1 };
const post = params => fetch(`${base}/api/experiments/mechanical`, { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({...defaults,...params}) });
const mv = (m,v) => m.map(row=>row.reduce((sum,value,j)=>sum+value*v[j],0));
const dot = (a,b) => a.reduce((sum,value,i)=>sum+value*b[i],0);
const close = (a,b,label) => assert(Math.abs(a-b) < 1e-10*Math.max(1,Math.abs(b)),`${label}: ${a} vs ${b}`);

async function verify(parameters) {
  const response = await post(parameters);
  assert.equal(response.status,200);
  const data = await response.json();
  assert.equal(data.dataOrigin,'synthetic');
  assert.equal(data.method,'semi-implicit-euler');
  assert.equal(data.samples.length,Math.ceil(data.request.duration/data.request.step)+1);
  close(data.samples.at(-1).time,data.request.duration,'Final time');
  for (const [index,sample] of data.samples.entries()) {
    assert(Object.values(sample).flat().every(Number.isFinite),'Finite sample values');
    const kq = mv(data.k,sample.displacement), dv = mv(data.d,sample.velocity), ma = mv(data.m,sample.acceleration);
    const force = [data.request.forceAmplitude*Math.sin(2*Math.PI*data.request.frequency*sample.time),0,0];
    for (let j=0;j<3;j++) {
      close(sample.force[j],force[j],'External force');
      close(sample.springForce[j],kq[j],'Kq'); close(sample.dampingForce[j],dv[j],'Dv');
      close(ma[j]+dv[j]+kq[j],force[j],'Ma+Dv+Kq=f');
    }
    close(sample.energy,0.5*(dot(sample.velocity,mv(data.m,sample.velocity))+dot(sample.displacement,kq)),'Energy');
    if (index>0) {
      const before=data.samples[index-1], h=sample.time-before.time;
      assert(h>0 && h<=data.request.step+1e-12);
      for (let j=0;j<3;j++) {
        close(sample.velocity[j],before.velocity[j]+h*before.acceleration[j],'Velocity step');
        close(sample.displacement[j],before.displacement[j]+h*sample.velocity[j],'Displacement step');
      }
    }
  }
  console.log(`PASS mechanical: d=${data.request.damping}, F=${data.request.forceAmplitude}, h=${data.request.step}, samples=${data.samples.length}`);
  return data;
}

const free = await verify({});
assert(free.samples.at(-1).energy < free.samples[0].energy,'Damped free energy declines overall');
await verify({ forceAmplitude:1.5, frequency:1.2 });
await verify({ damping:0 });
const zero = await verify({ displacement:0 });
assert(zero.samples.every(point=>point.energy===0));
await verify({ duration:1.003 });
await verify({ mass:0.5,stiffness:30,damping:2,displacement:-0.3,forceAmplitude:2,frequency:2,step:0.02,duration:20 });
const coarse = await verify({step:0.02}), fine = await verify({step:0.005});
const state = data => [...data.samples.at(-1).displacement,...data.samples.at(-1).velocity];
const distance = (a,b) => Math.hypot(...state(a).map((value,i)=>value-state(b)[i]));
assert(distance(free,fine) < distance(coarse,fine),'Refining the step approaches the fine reference');
for (const params of [{mass:0},{stiffness:1000},{damping:-1},{step:0},{step:0.001},{duration:100},{forceAmplitude:3},{frequency:0},{displacement:5}])
  assert.equal((await post(params)).status,400);
console.log('PASS mechanical: force balance, every Euler step, energy, refinement, invalid input');
