import assert from 'node:assert/strict';

const baseUrl = process.env.COURSEWORK_API_URL || 'http://127.0.0.1:5187';
const post = body => fetch(`${baseUrl}/api/experiments/newton`, {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
});
const norm = matrix => Math.hypot(...matrix.flat());
const multiply = (a, b) => a.map(row => b[0].map((_, j) => row.reduce((sum, value, k) => sum + value * b[k][j], 0)));
const add = (a, b) => a.map((row, i) => row.map((value, j) => value + b[i][j]));
const subtract = (a, b) => a.map((row, i) => row.map((value, j) => value - b[i][j]));

assert.equal((await fetch(`${baseUrl}/api/health`)).status, 200);
for (const dimension of [2, 5, 10]) {
  const response = await post({ dimension, tolerance: 1e-11, maxIterations: 40 });
  assert.equal(response.status, 200);
  const result = await response.json();
  assert.equal(result.converged, true);
  assert.equal(result.schemaVersion, 2);
  assert.equal(result.dataOrigin, 'synthetic');
  assert.equal(result.history.length, result.iterations);
  assert.equal(result.solution.length, dimension);
  assert(result.solution.every(row => row.length === dimension && row.every(Number.isFinite)));
  // Independently verify JSON matrix layout and the stated residual definition.
  const residual = add(add(multiply(result.a, multiply(result.solution, result.solution)),
    multiply(result.b, result.solution)), result.c);
  const relative = norm(residual) / Math.max(1, norm(result.c));
  assert(relative < 1e-10);
  assert(Math.abs(relative - result.relativeResidual) < 1e-13);
  assert(norm(subtract(result.solution, result.exactSolution)) / norm(result.exactSolution) < 1e-8);
  const vec = a => a[0].flatMap((_, j) => a.map(row => row[j]));
  const close = (a,b,label) => assert(norm(subtract(a,b)) < 1e-10 * Math.max(1,norm(b)), label);
  let previous = result.initialGuess;
  close(result.initialResidualMatrix, result.c, 'F(0)=C');
  for (const step of result.history) {
    close(step.previousSolution, previous, 'Trace continuity');
    close(step.solution, add(previous,step.correction), 'Newton update');
    close(step.squaredSolution,multiply(previous,previous),'X squared');
    close(step.quadraticTerm,multiply(result.a,step.squaredSolution),'Quadratic term');
    close(step.linearTerm,multiply(result.b,previous),'Linear term');
    close(step.residualBefore,add(add(step.quadraticTerm,step.linearTerm),result.c),'Residual before');
    close(step.residualMatrix,add(add(multiply(result.a,multiply(step.solution,step.solution)),multiply(result.b,step.solution)),result.c),'Residual after');
    close(step.leftCoefficient,add(multiply(result.a,previous),result.b),'Left coefficient');
    assert.deepEqual([...step.permutation].sort((a,b)=>a-b),Array.from({length:dimension**2},(_,i)=>i));
    close(multiply(step.lower,step.upper),step.permutation.map(i=>step.jacobian[i]),'PJ=LU');
    const column = values => values.map(value=>[value]);
    close(column(step.rightHandSide),column(vec(step.residualBefore).map(value=>-value)),'rhs=-vec(F)');
    close(column(step.correctionVector),column(vec(step.correction)),'Column-major correction');
    close(multiply(step.jacobian,column(step.correctionVector)),column(step.rightHandSide),'Jh=b');
    close(column(step.permutedRightHandSide),column(step.permutation.map(i=>step.rightHandSide[i])),'Pb');
    close(multiply(step.lower,column(step.forwardSolution)),column(step.permutedRightHandSide),'Ly=Pb');
    close(multiply(step.upper,column(step.correctionVector)),column(step.forwardSolution),'Uh=y');
    previous = step.solution;
  }
  console.log(`PASS API n=${dimension}: iterations=${result.iterations}, residual=${relative}`);
}
const limited = await (await post({ dimension: 5, tolerance: 1e-11, maxIterations: 1 })).json();
assert.equal(limited.converged, false);
assert.equal(limited.iterations, 1);
for (const request of [
  { dimension: 1000, tolerance: 1e-11, maxIterations: 40 },
  { dimension: 5, tolerance: 0, maxIterations: 40 },
  { dimension: 5, tolerance: 1e-11, maxIterations: 0 },
  { dimension: 5, tolerance: 1e-11, maxIterations: 101 },
]) assert.equal((await post(request)).status, 400);
console.log('PASS API: iteration limit and invalid-input handling');
