import React, { useState } from 'react';
import { MathView, MatrixView, Icon, Transport, InspectorNav, LineChart, usePlayback, ExportButton, experiment } from './components';
import { phases } from './math-format';

const sci = value => value == null ? '—' : value === 0 ? '0' : value.toExponential(3);

export function NewtonLab({ active = true }) {
  const [dimension, setDimension] = useState(5), [tolerance, setTolerance] = useState('1e-11'), [maxIterations, setMaxIterations] = useState(40);
  const [result, setResult] = useState(null), [busy, setBusy] = useState(false), [error, setError] = useState(''), [precision, setPrecision] = useState(5);
  const playback = usePlayback(result ? result.history.length * 4 : 0, 1600, 1, active);
  const frame = playback.position, iterationIndex = Math.max(0, Math.ceil(frame / 4) - 1), phase = (frame - 1) % 4;
  const step = result?.history[iterationIndex];
  const completed = Math.floor(frame / 4);
  const residual = result ? (completed === 0 ? result.initialRelativeResidual : result.history[completed - 1].relativeResidual) : null;
  async function run(event) {
    event.preventDefault(); playback.reset(); setBusy(true); setError(''); setResult(null);
    try { setResult(await experiment('newton', { dimension, tolerance: Number(tolerance), maxIterations })); }
    catch (failure) { setError(failure.message); } finally { setBusy(false); }
  }
  const card = (title, tex, data, accent = false) => <MatrixView key={`${title}-${iterationIndex}`} title={title} tex={tex} data={data} precision={precision} accent={accent} />;
  const matrixCards = !result ? [] : frame === 0 ? [
    card('Початкове наближення', 'X_0', result.initialGuess, true), card('Початкова нев’язка', 'F(X_0)', result.initialResidualMatrix),
  ] : phase === 0 ? [
    card('Поточне наближення', 'X_k', step.previousSolution), card('Квадрат матриці', 'X_k^2', step.squaredSolution),
    card('Квадратичний доданок', 'AX_k^2', step.quadraticTerm), card('Лінійний доданок', 'BX_k', step.linearTerm), card('Нев’язка до кроку', 'F(X_k)', step.residualBefore, true),
  ] : phase === 1 ? [
    card('Лівий коефіцієнт', 'AX_k+B', step.leftCoefficient), card('Матриця Якобіана', 'J_k', step.jacobian, true),
    card('Нижня трикутна матриця', 'L', step.lower), card('Верхня трикутна матриця', 'U', step.upper),
    card('Перестановка рядків (від 1)', 'p', step.permutation.map(i => i + 1)),
  ] : phase === 2 ? [
    card('Права частина', 'b=-\\mathrm{vec}(F(X_k))', step.rightHandSide), card('Переставлена права частина', 'Pb', step.permutedRightHandSide),
    card('Прямий хід', 'y', step.forwardSolution), card('Розв’язок системи', '\\mathrm{vec}(H_k)', step.correctionVector), card('Поправка Ньютона', 'H_k', step.correction, true),
  ] : [
    card('Попереднє наближення', 'X_k', step.previousSolution), card('Поправка', 'H_k', step.correction),
    card('Нове наближення', 'X_{k+1}', step.solution, true), card('Нова нев’язка', 'F(X_{k+1})', step.residualMatrix),
  ];
  return <div className="lab-layout"><aside className="control-panel panel"><div className="section-label"><span>КОНФІГУРАЦІЯ</span><span>01</span></div>
    <div className="control-equation"><MathView tex="AX^2+BX+C=0" block /></div>
    <form onSubmit={run}><label>Розмір матриці<select value={dimension} onChange={e => setDimension(Number(e.target.value))}>{[2,5,10].map(n => <option key={n} value={n}>{n} × {n}</option>)}</select></label>
      <label>Допуск збіжності<select value={tolerance} onChange={e => setTolerance(e.target.value)}>{['1e-6','1e-9','1e-11','1e-13'].map(value => <option key={value}>{value}</option>)}</select></label>
      <label>Максимум ітерацій<input type="number" required min="1" max="100" value={maxIterations} onChange={e => setMaxIterations(Number(e.target.value))} /></label>
      <button className="primary wide" disabled={busy} type="submit"><Icon name="play" />{busy ? 'Обчислення…' : 'Розрахувати траєкторію'}</button>
    </form><div className="control-note"><span className="note-dot" />Контрольна задача з відомим <MathView tex="X_*" />. Початкове наближення <MathView tex="X_0=0" />.</div>
    <div className="control-detail"><span>Ядро</span><b>F# · Newton / LU</b><span>Дані</span><b>Синтетичні</b><span>Векторизація</span><b>За стовпцями</b></div>
    <p className="muted small">Спочатку обчислюється вся траса. Плеєр відтворює її етапи, а не уповільнює розв’язувач.</p>
  </aside><div className="lab-content">
    {error && <p role="alert" className="error">{error}</p>}
    {!result && <section className="panel welcome"><div className="welcome-grid" aria-hidden="true">{Array.from({length:25},(_,i)=><span key={i}>{i % 6 === 0 ? '1' : '0'}</span>)}</div><span className="eyebrow">ДОСЛІДЖУЙТЕ, А НЕ ЛИШЕ СПОСТЕРІГАЙТЕ</span><h2>{busy ? 'F# обчислює повну трасу…' : 'Кожна матриця. Кожен крок.'}</h2><p>Налаштуйте задачу та розрахуйте траєкторію. Далі керуйте ітераціями, досліджуйте LU-фактори й перевіряйте точні значення.</p><div className="welcome-stages">{phases.map((item,i)=><span key={item.short}><b>0{i+1}</b>{item.short}</span>)}</div></section>}
    {result && <>
      <section className="panel playback-panel"><div className="panel-heading"><div><span className="eyebrow">ЗАПИС ОБЧИСЛЕНЬ · {result.request.dimension} × {result.request.dimension}</span><h2>{frame === 0 ? 'Початковий стан' : `Ітерація ${iterationIndex + 1} / ${result.iterations}`}</h2></div><ExportButton data={result} name={`newton-trace-n${result.request.dimension}.json`} /></div>
        <div className="metrics"><div><span>Завершено ітерацій</span><strong>{completed}<small> / {result.iterations}</small></strong></div><div><span>Поточна нев’язка</span><strong>{sci(residual)}</strong></div><div><span>Похибка до X*</span><strong>{sci(completed ? result.history[completed-1].relativeError : 1)}</strong></div></div>
        <Transport playback={playback} last={result.history.length * 4} label={`Кадр ${frame} / ${result.history.length * 4}`} />
        <div className="phase-tabs">{phases.map((item,i) => <button key={item.short} className={frame > 0 && phase === i ? 'active' : ''} onClick={() => playback.seek(iterationIndex * 4 + i + 1)}><span>0{i+1}</span>{item.short}</button>)}</div>
        <p className="run-status"><span className={`status-dot ${result.converged ? '' : 'warning'}`} />Підсумок повного запуску: {result.converged ? 'критерій зупинки виконано' : 'досягнуто ліміту без збіжності'} · τ = {result.request.tolerance}</p>
      </section>
      <section className="panel"><div className="panel-heading"><h2>Збіжність</h2><span className="caption">НОРМОВАНА НЕВ’ЯЗКА</span></div><LineChart log cursor={completed} xLabel="Ітерація k" yLabel="Логарифмічна шкала" series={[{name:'Повна траса', points:[[0,result.initialRelativeResidual], ...result.history.map(item=>[item.iteration,item.relativeResidual])]}]} /><p className="muted small">Курсор — остання завершена ітерація. Значення нижче 10⁻¹⁸ обмежені лише на графіку.</p></section>
      <section className="inspector"><div className="panel-heading"><div><span className="eyebrow">ІНСПЕКТОР КРОКУ</span><h2>{frame === 0 ? 'Вхідний стан' : phases[phase].title}</h2></div><label className="precision">Значущих цифр<select value={precision} onChange={e => setPrecision(Number(e.target.value))}>{[4,5,8,12].map(value=><option key={value}>{value}</option>)}</select></label></div>
        <div className="formula-strip"><MathView tex={frame === 0 ? 'X_0=0,\\quad F(X_0)=C' : phases[phase].tex} block /></div>
        {frame > 0 && <p className="muted small">k = {iterationIndex}. {phase === 1 ? 'Перестановка p задає рядки PJ = J[p, :]. LU-фактори відтворені F#-ядром для цього кроку.' : phase === 2 ? 'vec розгортає матрицю за стовпцями. Поправка взята з фактичної історії розв’язувача.' : phase === 3 ? `‖Hₖ‖F = ${sci(step.stepNorm)} · min |uᵢᵢ| = ${sci(step.minimumPivot)} · ‖F(Xₖ₊₁)‖F = ${sci(step.absoluteResidual)}` : 'Матричний квадрат X² — добуток X·X, не поелементне піднесення до квадрата.'}</p>}
        <InspectorNav playback={playback} last={result.history.length * 4} label={frame === 0 ? 'X₀ · Початок' : `Ітерація ${iterationIndex+1} · ${phases[phase].short}`} />
        <div className="matrix-grid">{matrixCards}</div>
      </section>
      <details className="panel detail-panel"><summary>Коефіцієнти задачі та точний розв’язок <span>A · B · C · X*</span></summary><div className="matrix-grid">{card('Квадратичний коефіцієнт','A',result.a)}{card('Лінійний коефіцієнт','B',result.b)}{card('Вільний член','C',result.c)}{card('Контрольний розв’язок','X_*',result.exactSolution)}</div></details>
      <details className="panel detail-panel"><summary>Повна історія ітерацій <span>{result.iterations} записів</span></summary><div className="table-wrap"><table><thead><tr><th>Ітерація</th><th>Нев’язка</th><th>Похибка</th><th>‖H‖F</th><th>min |uᵢᵢ|</th></tr></thead><tbody>{result.history.map(item=><tr key={item.iteration} className={item.iteration===completed?'selected-row':''}><td><button className="text-button" onClick={()=>playback.seek(item.iteration*4)}>k = {item.iteration} ↗</button></td><td>{sci(item.relativeResidual)}</td><td>{sci(item.relativeError)}</td><td>{sci(item.stepNorm)}</td><td>{sci(item.minimumPivot)}</td></tr>)}</tbody></table></div></details>
    </>}
  </div></div>;
}
