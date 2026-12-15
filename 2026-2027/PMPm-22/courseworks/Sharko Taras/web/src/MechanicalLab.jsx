import React, { useMemo, useState } from 'react';
import { MathView, MatrixView, Icon, Transport, InspectorNav, LineChart, usePlayback, ExportButton, experiment } from './components';
import { mechanicalFormulas } from './math-format';

const initial = { mass: 1, stiffness: 12, damping: 0.35, displacement: 0.15, duration: 10, step: 0.01, forceAmplitude: 0, frequency: 1 };
const colors = ['#8fe7c5', '#9eabff', '#f6b77d'];

function Chain({ sample, masses }) {
  const q = sample?.displacement || [initial.displacement, 0, 0];
  // Bounded display mapping prevents overlap even for large resonant displacements.
  const positions = [180, 380, 580].map((base,i) => base + 65 * Math.tanh(q[i] / 0.2));
  const left = [40, ...positions.map(x => x + 37)], right = [...positions.map(x => x - 37), 720];
  const spring = (start, end) => Array.from({length:17}, (_,i) => `${start + (end-start)*i/16},${i===0 || i===16 ? 150 : 150 + (i%2 ? -8 : 8)}`).join(' ');
  return <svg className="chain-scene" viewBox="0 0 760 290" role="img" aria-label="Рух трьох мас, з’єднаних пружинами та демпферами">
    <defs><pattern id="scene-grid" width="24" height="24" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r=".8" fill="#29343d" /></pattern><pattern id="wall-hatch" width="7" height="7" patternUnits="userSpaceOnUse"><path d="M0 7 7 0" stroke="#51606e" strokeWidth="1" /></pattern></defs>
    <rect width="760" height="290" fill="url(#scene-grid)" />
    <line x1="40" y1="188" x2="720" y2="188" stroke="#3b4651" />
    {[180,380,580].map((x,i)=><g key={x}><line x1={x} y1="66" x2={x} y2="224" stroke="#667482" strokeDasharray="3 6" opacity=".35" /><text x={x} y="56" textAnchor="middle" className="scene-label">q{i+1} = {q[i].toFixed(4)} м</text></g>)}
    <rect x="22" y="112" width="18" height="76" fill="url(#wall-hatch)" /><rect x="720" y="112" width="18" height="76" fill="url(#wall-hatch)" />
    {left.map((x,i)=><g key={i}><polyline points={spring(x,right[i])} fill="none" stroke="#768795" strokeWidth="1.7" /><path d={`M${x} 172 H${(x+right[i])/2-10} v-5 h20 v10 h-20 v-10 M${(x+right[i])/2} 172 H${right[i]}`} fill="none" stroke="#566878" strokeWidth="1.3" /></g>)}
    {positions.map((x,i)=><g key={i}><rect x={x-37} y="112" width="74" height="72" rx="8" fill="#16272b" stroke={colors[i]} strokeWidth="1.5" /><rect x={x-30} y="118" width="60" height="2" rx="1" fill={colors[i]} opacity=".45" /><text x={x} y="143" textAnchor="middle" fill={colors[i]} className="mass-label">m{i+1}</text><text x={x} y="164" textAnchor="middle" className="scene-label">{masses[i].toFixed(2)} кг</text><circle cx={x-22} cy="186" r="4" fill={colors[i]} /><circle cx={x+22} cy="186" r="4" fill={colors[i]} /></g>)}
    <text x="40" y="264" className="scene-label">Пунктир — рівновага</text><text x="720" y="264" textAnchor="end" className="scene-label">Зміщення візуально нормовані</text>
  </svg>;
}

export function MechanicalLab({ active = true }) {
  const [parameters, setParameters] = useState(initial), [result, setResult] = useState(null), [busy, setBusy] = useState(false), [error, setError] = useState('');
  const [precision, setPrecision] = useState(5);
  const playback = usePlayback(result ? result.samples.length - 1 : 0, (result?.request.step || 0.01) * 1000 * 4, 4, active);
  const sample = result?.samples[playback.position], previous = result?.samples[Math.max(0,playback.position-1)];
  const curves = useMemo(() => result ? [0,1,2].map(i => ({name:`q${i+1}`, points:result.samples.map(point=>[point.time,point.displacement[i]])})) : [], [result]);
  const energyCurve = useMemo(() => result ? [{name:'E(t)', points:result.samples.map(point=>[point.time,point.energy])}] : [], [result]);
  async function run(event) {
    event.preventDefault(); playback.reset(); setBusy(true); setError(''); setResult(null);
    try { setResult(await experiment('mechanical',parameters)); }
    catch (failure) { setError(failure.message); } finally { setBusy(false); }
  }
  const change = (key, value) => setParameters(current=>({...current,[key]:Number(value)}));
  const card = (title, tex, data, accent=false) => <MatrixView key={title} title={title} tex={tex} data={data} precision={precision} accent={accent} />;
  return <div className="lab-layout"><aside className="control-panel panel"><div className="section-label"><span>ПАРАМЕТРИ МОДЕЛІ</span><span>02</span></div><div className="control-equation"><MathView tex={mechanicalFormulas.motion} block /></div>
    <form onSubmit={run}><div className="field-pair"><label>Маса m, кг<input type="number" min="0.5" max="3" step="0.1" required value={parameters.mass} onChange={e=>change('mass',e.target.value)} /></label><label>Жорсткість k, Н/м<input type="number" min="2" max="30" step="1" required value={parameters.stiffness} onChange={e=>change('stiffness',e.target.value)} /></label></div>
      <label>Демпфування d, Н·с/м<input type="number" min="0" max="2" step="0.05" required value={parameters.damping} onChange={e=>change('damping',e.target.value)} /></label>
      <label>Початкове зміщення q₁, м<input type="number" min="-0.3" max="0.3" step="0.01" required value={parameters.displacement} onChange={e=>change('displacement',e.target.value)} /></label>
      <div className="field-pair"><label>Сила F₀, Н<input type="number" min="0" max="2" step="0.1" required value={parameters.forceAmplitude} onChange={e=>change('forceAmplitude',e.target.value)} /></label><label>Частота ν, Гц<input type="number" min="0.2" max="2" step="0.1" required value={parameters.frequency} onChange={e=>change('frequency',e.target.value)} /></label></div>
      <div className="field-pair"><label>Час, с<select value={parameters.duration} onChange={e=>change('duration',e.target.value)}>{[5,10,20].map(value=><option key={value}>{value}</option>)}</select></label><label>Крок h, с<select value={parameters.step} onChange={e=>change('step',e.target.value)}>{[0.005,0.01,0.02].map(value=><option key={value}>{value}</option>)}</select></label></div>
      <button className="primary wide" disabled={busy} type="submit"><Icon name="wave" />{busy ? 'Обчислення…' : 'Розрахувати симуляцію'}</button>
    </form><p className="control-note">F₀ = 0 — вільні коливання; F₀ &gt; 0 — гармонічна сила на першій масі.</p><p className="muted small">Маси: [m; 1.2m; 0.8m]. Пружини: [2k; k; 1.4k; k]. Усі чотири демпфери мають коефіцієнт d. Параметри синтетичні, в одиницях SI.</p><p className="muted small">Це окрема часова інтеграція механічної моделі, не анімація Newton-ітерацій.</p>
  </aside><div className="lab-content">
    {error && <p role="alert" className="error">{error}</p>}
    <section className="panel simulation-panel"><div className="panel-heading"><div><span className="eyebrow">МАСОВО-ПРУЖИННИЙ ЛАНЦЮЖОК</span><h2>{result ? (result.request.forceAmplitude > 0 ? 'Вимушені коливання' : 'Вільні коливання') : 'Механічний стенд'}</h2></div>{result && <ExportButton data={result} name="mechanical-trace.json" />}</div>
      <Chain sample={sample} masses={result?.masses || [1,1.2,0.8]} />
      {result ? <><div className="metrics"><div><span>Час симуляції</span><strong>{sample.time.toFixed(3)}<small> с</small></strong></div><div><span>Енергія системи</span><strong>{sample.energy.toExponential(3)}<small> Дж</small></strong></div><div><span>Крок інтегрування</span><strong>{playback.position}<small> / {result.samples.length-1}</small></strong></div></div><Transport playback={playback} last={result.samples.length-1} label={`t = ${sample.time.toFixed(3)} с`} rangeLabel="Крок симуляції" /><p className="muted small">h = {result.request.step} с · m = {result.request.mass} кг · k = {result.request.stiffness} Н/м · d = {result.request.damping} Н·с/м · F₀ = {result.request.forceAmplitude} Н · ν = {result.request.frequency} Гц. Плеєр відтворює збережену F#-траєкторію; ручний перехід — рівно один крок.</p></> : <div className="simulation-empty"><span className="status-dot warning" /><p>{busy ? 'F# інтегрує рівняння руху…' : 'Попередній вигляд. Розрахуйте симуляцію, щоб запустити рух.'}</p></div>}
    </section>
    {result && <>
      <section className="panel"><div className="panel-heading"><h2>Траєкторії зміщень</h2><span className="caption">ПОВНИЙ ЗАПИС</span></div><LineChart series={curves} cursor={sample.time} xLabel="Час t, с" yLabel="Зміщення, м" /></section>
      <section className="panel"><div className="panel-heading"><h2>Енергія</h2><MathView tex={mechanicalFormulas.energy} /></div><LineChart series={energyCurve} cursor={sample.time} xLabel="Час t, с" yLabel="Енергія, Дж" /><p className="muted small">Для вільної системи демпфування розсіює енергію; напівнеявний Euler має похибку дискретизації. Зовнішня сила може збільшувати енергію.</p></section>
      <section className="inspector"><div className="panel-heading"><div><span className="eyebrow">ІНСПЕКТОР ІНТЕГРУВАННЯ</span><h2>Стан на кроці {playback.position}</h2></div><label className="precision">Значущих цифр<select value={precision} onChange={e=>setPrecision(Number(e.target.value))}>{[4,5,8,12].map(value=><option key={value}>{value}</option>)}</select></label></div>
      <div className="formula-strip"><MathView tex={mechanicalFormulas.step} block /></div>
      <p className="muted small">{playback.position === 0 ? 'Початковий стан, оновлення ще не виконувалось.' : `Перехід із j = ${playback.position-1}, t = ${previous.time.toFixed(3)} с; фактичний h = ${(sample.time-previous.time).toFixed(5)} с.`} Прискорення праворуч обчислене вже для поточного стану.</p>
      <InspectorNav playback={playback} last={result.samples.length-1} label={`Крок ${playback.position} · t = ${sample.time.toFixed(3)} с`} />
      <div className="matrix-grid vectors">{card('Зміщення зараз','q',sample.displacement,true)}{card('Швидкість зараз','v',sample.velocity)}{card('Прискорення зараз','a',sample.acceleration)}{card('Зовнішня сила','f(t)',sample.force)}{card('Пружна складова','Kq',sample.springForce)}{card('Демпфувальна складова','Dv',sample.dampingForce)}</div>
      {playback.position > 0 && <details className="panel detail-panel"><summary>Вхідні дані цього переходу <span>крок {playback.position-1}</span></summary><div className="matrix-grid vectors">{card('Попереднє зміщення','q_j',previous.displacement)}{card('Попередня швидкість','v_j',previous.velocity)}{card('Прискорення для оновлення','a_j',previous.acceleration)}</div></details>}
      </section>
      <details className="panel detail-panel"><summary>Матриці механічної моделі <span>M · D · K</span></summary><div className="matrix-grid">{card('Маси, кг','M',result.m)}{card('Демпфування, Н·с/м','D',result.d)}{card('Жорсткість, Н/м','K',result.k)}</div></details>
      <details className="panel detail-panel"><summary>Числовий журнал руху <span>{result.samples.length} станів</span></summary><History result={result} position={playback.position} seek={playback.seek} /></details>
    </>}
  </div></div>;
}

function History({ result, position, seek }) {
  const page = Math.floor(position/20), start = page*20;
  return <><div className="journal-pagination"><button className="secondary" disabled={page===0} onClick={()=>seek(Math.max(0,start-20))}>← 20 кроків</button><span>{start}–{Math.min(start+19,result.samples.length-1)}</span><button className="secondary" disabled={start+20>=result.samples.length} onClick={()=>seek(start+20)}>20 кроків →</button></div><div className="table-wrap"><table><thead><tr><th>Крок</th><th>t, с</th><th>q₁, м</th><th>q₂, м</th><th>q₃, м</th><th>E, Дж</th></tr></thead><tbody>{result.samples.slice(start,start+20).map((point,i)=><tr key={start+i} className={start+i===position?'selected-row':''}><td><button className="text-button" onClick={()=>seek(start+i)}>{start+i} ↗</button></td><td>{point.time.toFixed(3)}</td>{point.displacement.map((value,j)=><td key={j}>{value.toExponential(3)}</td>)}<td>{point.energy.toExponential(3)}</td></tr>)}</tbody></table></div></>;
}
