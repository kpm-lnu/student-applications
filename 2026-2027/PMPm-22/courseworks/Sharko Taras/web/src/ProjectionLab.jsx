import React, { useState } from 'react';
import { MathView, MatrixView, Icon, Transport, InspectorNav, LineChart, usePlayback, ExportButton, experiment } from './components';
import { projectionPhases, rationalBasisTex } from './projection-formulas';
import { AdiPlayback } from './AdiPlayback';
import { KrylovBasisView } from './KrylovBasisView';

const examples = {
  'diagonal-2': '1. Діагональні матриці (2 × 2)',
  'triangular-2': '2. Ненормальні трикутні матриці (2 × 2)',
  'energy-3': '3. Зростання нев’язки (3 × 1)',
  'tridiagonal-15': '4. Тридіагональна задача (15 × 15)',
};

const sci = v => v == null ? '—' : v === 0 ? '0' : v.toExponential(3);
const methodTitle = method => method === 'rational' ? 'Раціональний Крилов' : 'Поліноміальний Крилов';
const families = {
  diagonal: { title: 'Діагональний контроль', levels: ['s = 0.1 · вузький спектр', 's = 1 · попередній приклад', 's = 10 · широкий спектр'], hint: 'Змінюється розкид діагональних елементів. Незалежний контроль — поелементна формула.' },
  'spd-tridiagonal': { title: 'Симетрична тридіагональна', levels: ['μ = 1 · більший зсув', 'μ = 0.1 · менший зсув', 'μ = 0.001 · малий зсув'], hint: 'Зв’язки між сусідніми індексами. Менше μ збільшує число обумовленості оператора; контроль — синусний базис.' },
  nonnormal: { title: 'Несиметрична ненормальна', levels: ['γ = 0.25 · слабкий зв’язок', 'γ = 1 · середній зв’язок', 'γ = 3 · сильний зв’язок'], hint: 'Змінюється наддіагональ при незмінних власних значеннях. Контроль — рекуренція за елементами.' },
};
const reasons = { converged: 'допуск виконано', 'iteration-limit': 'ліміт кроків — допуск не виконано', 'basis-exhausted': 'базис вичерпано без збіжності', 'singular-projected-system': 'вироджена редукована система', 'singular-shifted-system': 'вироджений зсунутий оператор', 'numerical-failure': 'чисельний збій' };

export function ProjectionLab({ active = true }) {
  const [exampleId, setExampleId] = useState('diagonal-2');
  const [view, setView] = useState('krylov');
  const [adiShift, setAdiShift] = useState(2);
  const [dimension, setDimension] = useState(5), [rank, setRank] = useState(1), [tolerance, setTolerance] = useState('1e-11'), [limit, setLimit] = useState(15);
  const [family, setFamily] = useState('spd-tridiagonal'), [difficulty, setDifficulty] = useState('moderate');
  const [method, setMethod] = useState('polynomial'), [shift, setShift] = useState(1);
  const [result, setResult] = useState(null), [busy, setBusy] = useState(false), [error, setError] = useState(''), [precision, setPrecision] = useState(5);
  const last = result ? result.history.length * 4 : 0;
  const playback = usePlayback(last, 1600, 1, active && view === 'krylov');
  const frame = playback.position, index = Math.max(0, Math.ceil(frame / 4) - 1), phase = (frame - 1) % 4;
  const step = result?.history[index], completed = Math.floor(frame / 4), current = result?.history[completed - 1];
  const parameters = exampleId
    ? { exampleId, method, shift, adiShift }
    : { dimension, rank, family, difficulty, method, shift, tolerance: Number(tolerance), maxIterations: limit };
  const changed = result && Object.entries(parameters).some(([key, value]) => result.request[key] !== value);
  function chooseExample(id) {
    setExampleId(id);
    setMethod(id ? 'polynomial' : 'rational');
    setAdiShift(2);
    setShift(1);
    setView('krylov');
    setResult(null);
    setError('');
    playback.reset();
  }
  async function calculate(request) {
    playback.reset(); setBusy(true); setError(''); setResult(null);
    try { setResult(await experiment('sylvester-projection', request)); }
    catch (failure) { setError(failure.message); } finally { setBusy(false); }
  }
  function selectTrace(selected) {
    setView(selected === 'adi' ? 'adi' : 'krylov');
    if (selected !== 'adi' && selected !== result.request.method) {
      setMethod(selected);
      calculate({ ...parameters, method: selected });
    }
  }
  const card = (title, tex, data, accent = false) => data?.length && (typeof data[0] === 'number' || data[0]?.length)
    ? <MatrixView key={`${title}-${index}`} title={title} tex={tex} data={data} precision={precision} accent={accent} /> : <p key={title} className="muted small">{title}: порожній блок.</p>;
  function stepMatrices() {
    if (frame === 0) return [
      card('Коефіцієнт A', 'A', result.a), card('Коефіцієнт B', 'B', result.b),
      card('Початкові вектори для стовпців', 'F', result.f), card('Початкові вектори для рядків', 'G', result.g),
      card('Права частина', 'C=FG^T', result.c, true),
    ];
    switch (phase) {
      case 0: return [
        card('Кандидати для V', 'Z_V', step.leftCandidates), card('Кандидати для W', 'Z_W', step.rightCandidates),
        card('Базис для стовпців', 'V_k', step.v, true), card('Базис для транспонованих рядків', 'W_k', step.w, true),
      ];
      case 1: return [
        card('Дія A', 'AV_k', step.av), card('Дія транспонованої B', 'B^TW_k', step.btW),
        card('Проєкція A', 'H_k', step.reducedA), card('Проєкція B', 'J_k', step.reducedB),
        card('Проєкція правої частини', 'D_k', step.reducedC, true),
      ];
      case 2: return [
        card('Оператор малої задачі', 'K_k=I_s\\otimes H_k+J_k^T\\otimes I_r', step.reducedOperator),
        card('Нижня трикутна матриця', 'L', step.lower), card('Верхня трикутна матриця', 'U', step.upper),
        card('Перестановка рядків (від 1)', 'p', step.permutation.map(i => i + 1)),
        card('Права частина за стовпцями', 'b=\\operatorname{vec}(D_k)', step.rightHandSide),
        card('Після перестановки', 'Pb', step.permutedRightHandSide), card('Прямий хід', 'Lz=Pb', step.forwardSolution),
        card('Коефіцієнти наближення', 'Y_k', step.y, true),
      ];
      default: return [
        card('Відновлений розв’язок', 'X_k=V_kY_kW_k^T', step.solution, true),
        card('Повна нев’язка', 'R_k', step.residualMatrix), card('Умова Гальоркіна', 'V_k^TR_kW_k', step.galerkinResidual),
      ];
    }
  }
  function orthogonalization(events, label) {
    return events.map((event, i) => (
      <details className="panel detail-panel" key={`${label}-${i}-${index}`}>
        <summary>{label} · вектор {i + 1}
          <span>{event.accepted ? 'Додано до базису' : 'Відкинуто'} · ‖u‖ = {sci(event.remainderNorm)}</span>
        </summary>
        <p>За два проходи методу Грама-Шмідта віднімаємо складові вздовж уже прийнятих векторів. Якщо залишок перевищує поріг, нормуємо його й додаємо до базису.</p>
        <div className="matrix-grid">
          {card('Вхідний вектор', 'z', event.input)}
          {card('Коефіцієнти першого проходу', 'h^{(1)}', event.firstPass)}
          {card('Коефіцієнти другого проходу', 'h^{(2)}', event.secondPass)}
          {card('Залишок після двох проходів', 'u', event.remainder)}
        </div>
      </details>
    ));
  }
  return <div className="lab-layout"><aside className="control-panel panel"><h2>Умови задачі</h2>
    <div className="control-equation"><MathView tex="AX+XB=C" block /><MathView tex="C=FG^T" block /></div>
    <form onSubmit={e => { e.preventDefault(); calculate(parameters); }}>
      <label>Приклад<select aria-label="Приклад" value={exampleId} disabled={busy} onChange={e => chooseExample(e.target.value)}>
        <optgroup label="Приклади з курсової">{Object.entries(examples).map(([id, title]) => <option key={id} value={id}>{title}</option>)}</optgroup>
        <option value="">Інші параметри задачі</option>
      </select></label>
      {!exampleId && <label>Метод Крилова для покрокового перегляду<select value={method} onChange={e=>setMethod(e.target.value)}>{['polynomial','rational'].map(m=><option key={m} value={m}>{methodTitle(m)}</option>)}</select></label>}
      <label>Зсув раціонального методу σ<select value={shift} onChange={e=>setShift(Number(e.target.value))}>{(exampleId ? [0.1,1,10] : [0.001,0.1,1,10,100]).map(s=><option key={s} value={s}>{s}</option>)}</select></label>
      {exampleId === 'energy-3' && <label>Зсув ADI p<select value={adiShift} onChange={e => setAdiShift(Number(e.target.value))}>
        <option value={0.5}>0,5</option><option value={0.7755649623784323}>0,775565 (за власними значеннями)</option><option value={1}>1</option><option value={2}>2</option>
      </select></label>}
      {!exampleId && <><label>Сімейство матриць<select value={family} onChange={e => setFamily(e.target.value)}>{Object.entries(families).map(([key,item]) => <option key={key} value={key}>{item.title}</option>)}</select></label>
      <label>Параметр сімейства<select value={difficulty} onChange={e => setDifficulty(e.target.value)}>{['mild','moderate','hard'].map((key,i) => <option key={key} value={key}>{families[family].levels[i]}</option>)}</select></label>
      <p className="muted small">{families[family].hint}</p>
      <label>Розмір задачі<select value={dimension} onChange={e => setDimension(Number(e.target.value))}>{[2,5,10,15].map(n => <option key={n} value={n}>{n} × {n}</option>)}</select></label>
      <label>Ранг правої частини<select value={rank} onChange={e => setRank(Number(e.target.value))}>{[1,2].map(r => <option key={r} value={r}>{r}</option>)}</select></label>
      <label>Допуск проекції<select value={tolerance} onChange={e => setTolerance(e.target.value)}>{['1e-6','1e-9','1e-11','1e-13'].map(t => <option key={t}>{t}</option>)}</select></label>
      <label>Ліміт кроків Крилова<input type="number" min="1" max="15" required value={limit} onChange={e => setLimit(Number(e.target.value))} /></label></>}
      <button className="primary wide" type="submit" disabled={busy}><Icon name="play" />{busy ? 'Обчислення…' : 'Розрахувати'}</button></form>
  </aside><div className="lab-content">
    {error && <p className="error" role="alert">{error}</p>}
    {!result && <section className="panel"><h2>{busy ? 'Обчислюємо наближення…' : (examples[exampleId] ?? families[family].title)}</h2>
      <p>Натисніть «Розрахувати», щоб порівняти три методи й переглянути кроки обчислень.</p></section>}
    {result && <>
      {changed && <p className="configuration-notice" role="status">Налаштування змінено. Натисніть «Розрахувати», щоб оновити результати.</p>}
      <section className="panel"><div className="panel-heading"><h2>{examples[result.request.exampleId] ?? result.caseInfo.title}</h2><ExportButton data={result} name={'sylvester-' + result.caseId + '-' + result.request.method + '.json'} /></div><p>{result.caseInfo.description}</p>
        {!result.request.exampleId && <p>{methodTitle(result.request.method)}{result.request.method === 'rational' && ` · полюс −${result.request.shift}`}</p>}
        <div className="metrics"><div><span>Мінімальна сума власних значень</span><strong>{sci(result.caseInfo.spectralSeparation)}</strong></div><div><span>Число обумовленості оператора κ₂</span><strong>{result.caseInfo.operatorCondition2 == null ? 'не оцінювали' : sci(result.caseInfo.operatorCondition2)}</strong></div><div><span>Нормована нев’язка еталона</span><strong>{sci(result.caseInfo.referenceResidual)}</strong></div></div>
        <p className="muted small">{result.caseInfo.symmetric ? 'Для цих симетричних коефіцієнтів κ₂ обчислено за крайніми сумами власних значень.' : 'Для ненормальних коефіцієнтів самих лише власних значень недостатньо, щоб визначити обумовленість.'}</p>
      </section>
      {result.request.exampleId && <div className="trace-methods" role="group" aria-label="Метод для покрокового перегляду">
        {['polynomial', 'rational', 'adi'].map(id =>
          <button key={id} className="secondary" disabled={changed}
            aria-pressed={id === (view === 'adi' ? 'adi' : result.request.method)}
            onClick={() => selectTrace(id)}>{id === 'adi' ? 'Метод ADI' : methodTitle(id)}</button>)}
      </div>}
      {view === 'adi'
        ? <AdiPlayback result={result} precision={precision} active={active} />
        : <>
      <section className="panel playback-panel">
        <div className="panel-heading"><div>
          <span className="eyebrow">{methodTitle(result.request.method)} · X ∈ ℝ<sup>{result.a.length} × {result.b.length}</sup></span>
          <h2>{frame === 0 ? 'Вхідні матриці' : `Крок ${index + 1} · ${projectionPhases[phase].name}`}</h2>
        </div></div>
        <div className="metrics"><div><span>Завершено кроків</span><strong>{completed}<small> / {result.iterations}</small></strong></div><div><span>Поточна нормована нев’язка</span><strong>{sci(current?.relativeResidual ?? result.initialRelativeResidual)}</strong></div><div><span>Розмір останньої малої задачі</span><strong>{current ? `${current.leftDimension} × ${current.rightDimension}` : '—'}</strong></div></div>
        <Transport playback={playback} last={last} label={`Кадр ${frame} / ${last}`} rangeLabel="Крок проекційної траси" />
        {step && <div className="phase-tabs">
          {projectionPhases.map((item, i) =>
            <button key={item.name} className={frame > 0 && phase === i ? 'active' : ''}
              onClick={() => playback.seek(index * 4 + i + 1)}>{item.name}</button>)}
        </div>}
        <p className="run-status"><span className={`status-dot ${result.converged ? '' : 'warning'}`} />Підсумок повного запуску: {reasons[result.stopReason] ?? result.stopReason} · τ = {result.request.tolerance}</p>
      </section>
      <section className="inspector">
        <div className="panel-heading">
          <h2>{frame ? projectionPhases[phase].name : 'Постановка задачі'}</h2>
          <label className="precision">Значущих цифр
            <select value={precision} onChange={e => setPrecision(Number(e.target.value))}>
              {[4,5,8,12].map(p => <option key={p}>{p}</option>)}
            </select>
          </label>
        </div>
        <div className="formula-strip"><MathView tex={frame ? (phase===0 && result.request.method==='rational' ? rationalBasisTex : projectionPhases[phase].tex) : 'AX+XB=FG^T,\\quad X_0=0'} block /></div>
        {frame > 0 && <p className="muted small">Базис V містить {step.leftDimension} стовпців, W містить {step.rightDimension}. Похибки ортогональності: {sci(step.leftOrthogonality)} / {sci(step.rightOrthogonality)}.</p>}
        <InspectorNav playback={playback} last={last} label={frame ? `Крок ${index+1} · ${projectionPhases[phase].name}` : 'Вхідні дані'} />
        {frame > 0 && phase === 0 && <KrylovBasisView step={step} previous={result.history[index - 1]} />}
        {frame > 0 && phase === 3 && step.energyErrorSquared != null &&
          <p>Квадрат похибки в енергетичній нормі <MathView tex="(x_*-x_k)^T A (x_*-x_k)" /> дорівнює {Number(step.energyErrorSquared.toPrecision(8))}. Нормована нев’язка на цьому кроці дорівнює {sci(step.relativeResidual)}.</p>}
        <div className="matrix-grid">{stepMatrices()}</div>
        {frame > 0 && phase === 0 && <div className="orth-trace">
          {orthogonalization(step.leftOrthogonalization, 'Для стовпців (V)')}
          {orthogonalization(step.rightOrthogonalization, 'Для транспонованих рядків (W)')}
        </div>}
        {frame > 0 && phase === 0 && step.leftGeneration && <details className="panel detail-panel">
          <summary>Розв’язування зсунутих систем</summary>
          <p>Для останніх доданих базисних векторів розв’язуємо системи з матрицями A + σI та Bᵀ + σI. Розклади LU зберігаються для наступних кроків.</p>
          <div className="matrix-grid">{[
            ['V', result.leftShiftFactor, step.leftGeneration],
            ['W', result.rightShiftFactor, step.rightGeneration],
          ].map(([basis, factor, generation]) => <React.Fragment key={basis}>
            {card('Зсунута матриця для ' + basis, 'M', factor.matrix)}
            {card('Нижня трикутна матриця', 'L', factor.lower)}
            {card('Верхня трикутна матриця', 'U', factor.upper)}
            {card('Перестановка рядків (від 1)', 'p', factor.permutation.map(i => i + 1))}
            {card('Вхідний блок', 'Q_{new}', generation.input)}
            {card('Після перестановки', 'P Q_{new}', generation.permutedInput)}
            {card('Прямий хід', 'L H=P Q_{new}', generation.forward)}
          </React.Fragment>)}</div>
        </details>}
      </section>
      <section className="panel">
        <div className="panel-heading"><h2>Нев’язка й похибка наближення</h2></div>
        <LineChart log cursor={completed} xLabel="Крок Крилова k" yLabel="Логарифмічна шкала" series={[
          { name: 'Нормована нев’язка', points: [[0, result.initialRelativeResidual], ...result.history.map(s => [s.iteration, s.relativeResidual])] },
          { name: 'Відносна похибка до еталона', points: [[0, 1], ...result.history.map(s => [s.iteration, s.relativeError])] },
        ]} />
        <div className="formula-strip"><MathView tex="\rho_k=\frac{\|AX_k+X_kB-C\|_F}{\max(\|C\|_F,1)}" /></div>
        <p className="muted small">Вертикальна лінія позначає завершений крок. На логарифмічному графіку значення менші за 10⁻¹⁸ показано на рівні 10⁻¹⁸.</p>
      </section>
      </>}
      <section className="panel"><div className="panel-heading"><h2>Збіжність методів Крилова</h2></div><LineChart log xLabel="Крок побудови базису" yLabel="Логарифмічна шкала" series={[{name:methodTitle(result.request.method),points:[[0,result.initialRelativeResidual],...result.history.map(s=>[s.iteration,s.relativeResidual])]},{name:methodTitle(result.comparison.projection.method),points:[[0,result.initialRelativeResidual],...result.comparison.projection.history.map(s=>[s.iteration,s.relativeResidual])]}]} /></section>
      <section className="panel detail-panel"><div className="panel-heading"><h2>Контроль на тих самих даних</h2><span className="caption">ПІДСУМОК ПОВНОГО ЗАПУСКУ</span></div><div className="table-wrap"><table><thead><tr><th>Метод</th><th>Кроки</th><th>Нормована нев’язка</th><th>Похибка до еталона</th></tr></thead><tbody>
        <tr><td>{methodTitle(result.request.method)} {result.converged ? '✓' : '—'}</td><td>{result.iterations}</td><td>{sci(result.relativeResidual)}</td><td>{sci(result.relativeError)}</td></tr>
        <tr><td>{methodTitle(result.comparison.projection.method)} {result.comparison.projection.converged?'✓':'—'}</td><td>{result.comparison.projection.iterations}</td><td>{sci(result.comparison.projection.relativeResidual)}</td><td>{sci(result.comparison.projection.relativeError)}</td></tr>
        <tr><td>ADI, p = {result.comparison.adi.shift} {result.comparison.adi.converged ? '✓' : '—'}</td><td>{result.comparison.adi.iterations}</td><td>{sci(result.comparison.adi.relativeResidual)}</td><td>{sci(result.comparison.adi.relativeError)}</td></tr>
        <tr><td>Прямий контроль Кронекера</td><td>—</td><td>{sci(result.comparison.direct.relativeResidual)}</td><td>{sci(result.comparison.direct.relativeError)}</td></tr>
      </tbody></table></div><p className="muted small">Кроки методів мають різну вартість: це перевірка точності, не рейтинг швидкодії. {result.caseInfo.referenceDescription} За суворого допуску базиси можуть дорости до повного простору.</p><div className="formula-strip"><MathView tex={result.caseInfo.referenceTex} block /></div></section>
      <details className="panel detail-panel"><summary>Усі коефіцієнти й контрольні розв’язки <span>A · B · еталон · ADI · LU</span></summary><div className="matrix-grid">{card('Коефіцієнт A','A',result.a)}{card('Коефіцієнт B','B',result.b)}{card('Незалежний еталон','X_{ref}',result.exactSolution)}{card('Розв’язок ADI','X_{ADI}',result.comparison.adi.solution)}{card('Прямий розв’язок','X_{LU}',result.comparison.direct.solution)}{card('Власні значення A','\\lambda(A)',result.caseInfo.eigenvaluesA)}{card('Власні значення B','\\lambda(B)',result.caseInfo.eigenvaluesB)}</div></details>
      <details className="panel detail-panel"><summary>Історія просторів <span>{result.iterations} кроків</span></summary><div className="table-wrap"><table><thead><tr><th>k</th><th>r × s</th><th>Нев’язка</th><th>Похибка</th></tr></thead><tbody>{result.history.map(s => <tr key={s.iteration}><td>{s.iteration}</td><td>{s.leftDimension} × {s.rightDimension}</td><td>{sci(s.relativeResidual)}</td><td>{sci(s.relativeError)}</td></tr>)}</tbody></table></div></details>
      <details className="panel detail-panel"><summary>Обсяг побудови базисів <span>не повний час алгоритму</span></summary>{[[result.request.method,result.work],[result.comparison.projection.method,result.comparison.projection.work]].map(([m,w])=><p key={m}>{methodTitle(m)}: {w.shiftFactorizations} LU-факторизацій зсунутих матриць; {w.shiftSolveColumns} правих частин зсунутих систем; {w.basisMultiplicationColumns} стовпців для множень.</p>)}<p className="muted small">Не враховує редукцію, малу задачу, перевірку нев’язки й зберігання траси. Менше кроків не означає автоматично швидше.</p></details>
    </>}
  </div></div>;
}
