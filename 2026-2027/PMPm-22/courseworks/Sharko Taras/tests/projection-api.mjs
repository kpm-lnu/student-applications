import assert from 'node:assert/strict';
import { mkdirSync, writeFileSync } from 'node:fs';
import katex from '../web/node_modules/katex/dist/katex.mjs';
const base = process.env.COURSEWORK_API_URL || 'http://127.0.0.1:5187';
const post = body => fetch(`${base}/api/experiments/sylvester-projection`, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
const norm = a => Math.hypot(...a.flat());
const tr = a => a[0].map((_,j) => a.map(row => row[j]));
const mul = (a,b) => a.map(row => b[0].map((_,j) => row.reduce((s,x,k) => s+x*b[k][j],0)));
const add = (a,b) => a.map((r,i) => r.map((v,j) => v+b[i][j]));
const sub = (a,b) => a.map((r,i) => r.map((v,j) => v-b[i][j]));
const eye = n => Array.from({length:n},(_,i) => Array.from({length:n},(_,j) => +(i===j)));
const vec = a => tr(a).flat();
const col = a => a.map(x => [x]);
const close = (a,b,label) => { assert.deepEqual([a.length,a[0]?.length],[b.length,b[0]?.length],label); assert(norm(sub(a,b)) < 1e-10*Math.max(1,norm(b)),label); };
function verifyOrth(events, previous, target) {
  const basis = previous ? tr(previous) : [];
  for (const event of events) {
    const u = [...event.input];
    for (const coefficients of [event.firstPass,event.secondPass]) {
      assert.equal(coefficients.length,basis.length);
      for (let k=0;k<basis.length;k++) {
        const h = basis[k].reduce((s,v,i) => s+v*u[i],0);
        assert(Math.abs(h-coefficients[k])<1e-10);
        u.forEach((_,i) => {u[i]-=h*basis[k][i];});
      }
    }
    close(col(u),col(event.remainder),'MGS remainder');
    assert(Math.abs(norm(u)-event.remainderNorm)<1e-12);
    if (event.accepted) basis.push(u.map(v => v/event.remainderNorm));
  }
  close(tr(basis),target,'MGS basis');
}
const report = [];
for (const method of ['polynomial','rational']) for (const family of ['diagonal','spd-tridiagonal','nonnormal']) for (const difficulty of ['mild','moderate','hard']) for (const dimension of [2,5,10,15]) for (const rank of [1,2]) {
  const response = await post({dimension,rank,family,difficulty,method,maxIterations:15});
  assert.equal(response.status,200);
  const r = await response.json();
  assert.equal(r.schemaVersion,3);
  assert.equal(r.request.method,method);
  assert.equal(r.request.family,family); assert.equal(r.request.difficulty,difficulty);
  assert.equal(r.converged,r.relativeResidual<=r.request.tolerance);
  assert.equal(r.stopReason==='converged',r.converged);
  assert(r.caseInfo.referenceResidual < 1e-9);
  assert(r.caseInfo.spectralSeparation > 0);
  assert.equal(r.caseInfo.symmetric,family!=='nonnormal');
  if (family==='nonnormal') assert.equal(r.caseInfo.operatorCondition2,null);
  else assert(r.caseInfo.operatorCondition2 >= 1);
  katex.renderToString(r.caseInfo.referenceTex,{throwOnError:true,trust:false});
  close(mul(r.f,tr(r.g)),r.c,'factored RHS');
  let previous, addedLeft, addedRight, expansionColumns=0;
  for(const factor of [r.leftShiftFactor,r.rightShiftFactor]) if(factor) close(mul(factor.lower,factor.upper),factor.permutation.map(i=>factor.matrix[i]),'shift PLU');
  if(method==='rational' && r.history.length>1) {
    const shifted = a => a.map((row,i)=>row.map((x,j)=>x+(i===j?r.request.shift:0)));
    close(r.leftShiftFactor.matrix,shifted(r.a),'left shift sign');
    close(r.rightShiftFactor.matrix,shifted(tr(r.b)),'right transpose/shift sign');
  }
  for (const s of r.history) {
    if(!previous) { close(s.leftCandidates,r.f,'initial F');close(s.rightCandidates,r.g,'initial G'); }
    else {
      expansionColumns+=addedLeft[0].length+addedRight[0].length;
      for(const [input,candidates,generation,factor,coefficient] of [[addedLeft,s.leftCandidates,s.leftGeneration,r.leftShiftFactor,r.a],[addedRight,s.rightCandidates,s.rightGeneration,r.rightShiftFactor,tr(r.b)]]) {
        if(method==='polynomial') { assert.equal(generation,null);close(candidates,mul(coefficient,input),'polynomial candidates'); }
        else {
          close(generation.input,input,'previous accepted block');
          close(mul(factor.matrix,candidates),input,'shift solve');
          close(generation.permutedInput,factor.permutation.map(i=>input[i]),'shift Pb');
          close(mul(factor.lower,generation.forward),generation.permutedInput,'shift forward');
          close(mul(factor.upper,candidates),generation.forward,'shift backsolve');
        }
      }
    }
    close(mul(tr(s.v),s.v),eye(s.leftDimension),'V orthogonal');
    close(mul(tr(s.w),s.w),eye(s.rightDimension),'W orthogonal');
    verifyOrth(s.leftOrthogonalization,previous?.v,s.v);
    verifyOrth(s.rightOrthogonalization,previous?.w,s.w);
    close(mul(r.a,s.v),s.av,'AV'); close(mul(tr(r.b),s.w),s.btW,'BtW');
    close(mul(tr(s.v),s.av),s.reducedA,'Ar');
    close(mul(tr(s.w),mul(r.b,s.w)),s.reducedB,'Br');
    close(mul(mul(tr(s.v),r.c),s.w),s.reducedC,'Cr');
    close(add(mul(s.reducedA,s.y),mul(s.y,s.reducedB)),s.reducedC,'small Sylvester');
    close(mul(s.lower,s.upper),s.permutation.map(i => s.reducedOperator[i]),'PK=LU');
    close(col(vec(s.reducedC)),col(s.rightHandSide),'column major RHS');
    close(mul(s.reducedOperator,col(vec(s.y))),col(s.rightHandSide),'K vec(Y)=b');
    close(col(s.permutation.map(i => s.rightHandSide[i])),col(s.permutedRightHandSide),'Pb');
    close(mul(s.lower,col(s.forwardSolution)),col(s.permutedRightHandSide),'Lz=Pb');
    close(mul(s.upper,col(vec(s.y))),col(s.forwardSolution),'U vec(Y)=z');
    close(mul(mul(s.v,s.y),tr(s.w)),s.solution,'lifting');
    const residual = sub(add(mul(r.a,s.solution),mul(s.solution,r.b)),r.c);
    close(residual,s.residualMatrix,'true residual');
    close(mul(mul(tr(s.v),residual),s.w),s.galerkinResidual,'Galerkin residual');
    assert(norm(s.galerkinResidual)<1e-9*Math.max(1,norm(r.c)));
    assert(Math.abs(norm(residual)/Math.max(1,norm(r.c))-s.relativeResidual)<1e-12);
    addedLeft=s.v.map(row=>row.slice(previous?.leftDimension??0));
    addedRight=s.w.map(row=>row.slice(previous?.rightDimension??0));
    previous=s;
  }
  assert.equal(r.work.basisMultiplicationColumns,method==='polynomial'?expansionColumns:0);
  assert.equal(r.work.shiftSolveColumns,method==='rational'?expansionColumns:0);
  assert.equal(r.work.shiftFactorizations,method==='rational' && r.history.length>1?2:0);
  for (const s of [r,r.comparison.adi,r.comparison.direct,r.comparison.projection]) {
    const actual = norm(sub(add(mul(r.a,s.solution),mul(s.solution,r.b)),r.c))/Math.max(1,norm(r.c));
    assert(Number.isFinite(actual));
    assert(Math.abs(actual-s.relativeResidual)<1e-11*Math.max(1,actual));
    if ('converged' in s) assert.equal(s.converged,s.relativeResidual<=r.request.tolerance);
  }
  assert(r.relativeError<1e-8);
  assert(r.comparison.direct.relativeError<1e-9);
  assert(r.comparison.adi.converged || r.comparison.adi.iterations===r.comparison.adi.maxIterations);
  report.push({method,shift:r.request.shift,work:r.work,family,difficulty,dimension,rank,caseId:r.caseId,parameter:r.caseInfo.parameterValue,
    tolerance:r.request.tolerance,steps:r.iterations,converged:r.converged,stopReason:r.stopReason,
    leftDimension:r.history.at(-1)?.leftDimension,rightDimension:r.history.at(-1)?.rightDimension,
    residual:r.relativeResidual,error:r.relativeError,referenceResidual:r.caseInfo.referenceResidual,
    spectralSeparation:r.caseInfo.spectralSeparation,operatorCondition2:r.caseInfo.operatorCondition2,
    adiSteps:r.comparison.adi.iterations,adiConverged:r.comparison.adi.converged,adiResidual:r.comparison.adi.relativeResidual,
    history:r.history.map(s=>({iteration:s.iteration,leftDimension:s.leftDimension,rightDimension:s.rightDimension,residual:s.relativeResidual,error:s.relativeError}))});
  if(dimension===15 && rank===1) console.log(`PASS ${method} ${family}/${difficulty} n=15 q=1: steps=${r.iterations}, residual=${r.relativeResidual}`);
}
const limited = await (await post({dimension:5,maxIterations:1})).json();
assert.equal(limited.converged,false); assert.equal(limited.stopReason,'iteration-limit');
assert.equal(limited.history.length,1); assert(limited.relativeResidual>limited.request.tolerance);
for (const body of [{dimension:500},{rank:0},{rank:3},{tolerance:0},{tolerance:1e-15},{maxIterations:0},{maxIterations:16},{family:'unknown'},{family:null},{difficulty:'unknown'},{difficulty:null}]) assert.equal((await post(body)).status,400);
const backwards = await (await post({dimension:5,rank:1})).json();
assert.equal(backwards.request.family,'diagonal'); assert.equal(backwards.request.difficulty,'moderate');
assert(Math.abs(backwards.relativeResidual-2.978990278110763e-16)<1e-14);
assert.equal(report.length,144);
for(const body of [{method:'fake'},{method:null},{shift:0},{shift:-1},{shift:101},{shift:null}]) assert.equal((await post(body)).status,400);
for(const shift of [0.001,0.1,10,100]) {
  const r=await (await post({method:'rational',shift,dimension:15,family:'spd-tridiagonal',difficulty:'hard',maxIterations:15})).json();
  assert.equal(r.pole,-shift); assert(r.relativeError<1e-8);
  assert.equal(r.converged,r.relativeResidual<=r.request.tolerance);
}
const stress = await (await post({family:'nonnormal',difficulty:'hard',dimension:15,maxIterations:15,tolerance:1e-13})).json();
assert.equal(stress.converged,false);
assert(stress.relativeResidual>stress.request.tolerance);
assert.equal(stress.stopReason,'iteration-limit');
console.log(`PASS stress n=15 γ=3 τ=1e-13: correctly not converged, residual=${stress.relativeResidual}`);
if(process.argv.includes('--report')) {
  const folder = new URL('../artifacts/',import.meta.url);
  mkdirSync(folder,{recursive:true});
  writeFileSync(new URL('projection-method-grid.json',folder),JSON.stringify({generatedAt:new Date().toISOString(),dataOrigin:'synthetic',adiShift:2,adiMaxIterations:500,projectionMaxIterations:15,deflationTolerance:1e-12,cases:report,stress:{request:stress.request,converged:stress.converged,stopReason:stress.stopReason,residual:stress.relativeResidual}},null,2)+'\n');
}
console.log('PASS projection API: 144 cases, polynomial/rational full traces, shifted LU, independent references, shift sweep, limits, invalid inputs and compatibility');
