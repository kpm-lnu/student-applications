import assert from 'node:assert/strict';

const base = process.env.COURSEWORK_API_URL || 'http://127.0.0.1:5187';
async function run(exampleId, method, options = {}) {
  const response = await fetch(`${base}/api/experiments/sylvester-projection`, {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({exampleId, method, ...options}),
  });
  assert.equal(response.status, 200, `${exampleId}/${method}: ${response.status}`);
  return response.json();
}

const transpose = matrix => matrix[0].map((_, j) => matrix.map(row => row[j]));
const multiply = (a, b) => a.map(row => b[0].map((_, j) =>
  row.reduce((sum, value, k) => sum + value * b[k][j], 0)));
const add = (a, b, sign = 1) => a.map((row, i) => row.map((x, j) => x + sign * b[i][j]));
const identity = size => Array.from({length: size}, (_, i) =>
  Array.from({length: size}, (_, j) => Number(i === j)));
const norm = matrix => Math.hypot(...matrix.flat());
const column = values => values.map(x => [x]);
const shifted = (a, shift) => add(a, identity(a.length), shift);

function close(actual, expected, tolerance = 1e-12) {
  assert.ok(Math.abs(actual - expected) <= tolerance, `expected ${expected}, got ${actual}`);
}
function sameMatrix(actual, expected) {
  assert.deepEqual(actual.map(row => row.length), expected.map(row => row.length));
  close(norm(add(actual, expected, -1)), 0, 1e-12 * Math.max(1, norm(expected)));
}
function checkResidual({a, b, c}, step) {
  const residual = add(add(multiply(a, step.solution), multiply(step.solution, b)), c, -1);
  sameMatrix(step.residualMatrix, residual);
  close(step.relativeResidual, norm(residual) / Math.max(1, norm(c)), 8e-15);
}

function checkKrylov(result) {
  sameMatrix(result.c, multiply(result.f, transpose(result.g)));
  for (const [i, step] of result.history.entries()) {
    assert.equal(step.iteration, i + 1);
    sameMatrix(multiply(transpose(step.v), step.v), identity(step.leftDimension));
    sameMatrix(multiply(transpose(step.w), step.w), identity(step.rightDimension));
    sameMatrix(step.reducedA, multiply(transpose(step.v), multiply(result.a, step.v)));
    sameMatrix(step.reducedB, multiply(transpose(step.w), multiply(result.b, step.w)));
    sameMatrix(step.reducedC, multiply(multiply(transpose(step.v), result.c), step.w));
    sameMatrix(add(multiply(step.reducedA, step.y), multiply(step.y, step.reducedB)), step.reducedC);
    sameMatrix(multiply(multiply(step.v, step.y), transpose(step.w)), step.solution);
    checkResidual(result, step);
  }
  assert.ok(result.history.at(-2).relativeResidual > result.request.tolerance);
  assert.ok(result.history.at(-1).relativeResidual <= result.request.tolerance);
}

function checkAdi(result) {
  const {a, b, c} = result;
  const {iterations, shift, history, solution, converged} = result.comparison.adi;
  assert.ok(converged);
  assert.equal(history.length, iterations);
  const ap = shifted(a, shift), am = shifted(a, -shift);
  const bp = shifted(b, shift), bm = shifted(b, -shift);
  let previous = c.map(row => row.map(() => 0));
  for (const [i, step] of history.entries()) {
    assert.equal(step.iteration, i + 1);
    sameMatrix(multiply(ap, step.half), add(c, multiply(previous, bm), -1));
    sameMatrix(multiply(step.solution, bp), add(c, multiply(am, step.half), -1));
    checkResidual(result, step);
    assert.equal(step.relativeResidual <= result.request.tolerance, i === iterations - 1);
    previous = step.solution;
  }
  sameMatrix(previous, solution);
}

const examples = [
  ['diagonal-2', 2, 2, 13],
  ['triangular-2', 2, 2, 11],
  ['energy-3', 3, 3, 612],
  ['tridiagonal-15', 15, 11, 14],
];
for (const [id, polynomial, rational, adi] of examples) {
  for (const method of ['polynomial', 'rational']) {
    const result = await run(id, method);
    const isPolynomial = method === 'polynomial';
    assert.equal(result.request.tolerance, id === 'tridiagonal-15' ? 1e-11 : 1e-12);
    assert.equal(result.request.rank, 1);
    assert.equal(result.request.shift, 1);
    assert.equal(result.comparison.adi.shift, 2);
    assert.ok(result.converged);
    assert.equal(result.iterations, isPolynomial ? polynomial : rational);
    assert.equal(result.history.length, result.iterations);
    assert.equal(result.comparison.projection.iterations, isPolynomial ? rational : polynomial);
    assert.equal(result.comparison.adi.iterations, adi);
    checkKrylov(result);
    checkAdi(result);

    const [first, second] = result.history;
    if (id === 'diagonal-2' || id === 'triangular-2') {
      const triangular = id === 'triangular-2';
      const offDiagonal = triangular ? 2 : 0;
      sameMatrix(result.a, [[1, offDiagonal], [0, 3]]);
      sameMatrix(result.b, [[2, offDiagonal], [0, 4]]);
      close(first.relativeResidual, triangular ? 2 / 7 : Math.SQRT2 / 5);
      const direction = (isPolynomial ? -1 : 1) / Math.SQRT2;
      sameMatrix(second.w, [[1 / Math.SQRT2, direction], [1 / Math.SQRT2, -direction]]);
      sameMatrix(second.v, triangular ? first.v : second.w);
      assert.equal(second.leftOrthogonalization[0].accepted, !triangular);
    }
    if (id === 'energy-3') {
      sameMatrix(result.exactSolution, column([16 / 3, -26 / 3, 2]));
      sameMatrix(second.leftCandidates, column(isPolynomial ? [1, 1 / 2, 0] : [38 / 69, -14 / 69, 3 / 69]));
      close(first.relativeResidual, 0.5);
      close(second.relativeResidual, isPolynomial ? 2 : Math.sqrt(205) / 8);
      close(first.energyErrorSquared, 13 / 3);
      close(second.energyErrorSquared, isPolynomial ? 4 : 1 / 4);
      sameMatrix(second.solution, column(isPolynomial ? [4 / 3, -2 / 3, 0] : [61 / 12, -98 / 12, 21 / 12]));
      for (const step of result.history) sameMatrix(step.w, [[1]]);
      const history = result.comparison.adi.history;
      sameMatrix(history[0].half, column([48 / 139, -10 / 139, 2 / 139]));
      close(history[499].relativeResidual, 1.34e-10, 5e-13);
      assert.ok(history[610].relativeResidual > 1e-12);
      assert.ok(history[611].relativeResidual <= 1e-12);
    }
    if (id === 'tridiagonal-15') {
      assert.equal(result.history.at(-1).y.length ** 2, isPolynomial ? 225 : 121);
      close(second.relativeResidual, isPolynomial ? 0.0463 : 0.00771, 5e-5);
      assert.equal(result.work.basisMultiplicationColumns, isPolynomial ? 28 : 0);
      assert.equal(result.work.shiftSolveColumns, isPolynomial ? 0 : 20);
    }
  }
  console.log(`PASS ${id} (polynomial / rational / ADI): ${polynomial} / ${rational} / ${adi}`);
}

for (const [shift, iterations] of [[0.1, 12], [10, 13]]) {
  assert.equal((await run('tridiagonal-15', 'rational', {shift})).iterations, iterations);
}
for (const [adiShift, iterations] of [[0.5, 315], [0.7755649623784323, 237], [1, 306]]) {
  const result = await run('energy-3', 'polynomial', {adiShift});
  close(result.comparison.adi.shift, adiShift);
  assert.equal(result.comparison.adi.iterations, iterations);
  checkAdi(result);
}
console.log('PASS additional ADI and rational shifts from the coursework');
