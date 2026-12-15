import assert from 'node:assert/strict';
import katex from 'katex';
import { matrixTex, numberTex, phases, mechanicalFormulas } from '../src/math-format.js';
import { projectionPhases, rationalBasisTex } from '../src/projection-formulas.js';

for (const tex of [rationalBasisTex,matrixTex([[0,1e-17],[-1.2345,1e8]]),...phases.map(item=>item.tex),...projectionPhases.map(item=>item.tex),...Object.values(mechanicalFormulas)]) {
  const html = katex.renderToString(tex,{throwOnError:true,trust:false});
  assert(html.includes('katex-html'));
  assert(!html.includes('katex-error'));
}
assert.equal(numberTex(0),'0');
assert(numberTex(1e-17).includes('10^{-17}'));
assert(matrixTex([[1,2],[3,4]]).includes('1 & 2 \\\\ 3 & 4'));
console.log('PASS KaTeX: matrices, small/large numbers, all step formulas');
