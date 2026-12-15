import React, { useEffect, useId, useMemo, useRef, useState } from 'react';
import katex from 'katex';
import 'katex/dist/katex.min.css';
import { matrixTex } from './math-format';

export function Icon({ name, size = 18 }) {
  const paths = {
    play: <path d="m8 5 11 7-11 7Z" />,
    pause: <path d="M8 5v14M16 5v14" />,
    back: <path d="m15 6-6 6 6 6" />,
    next: <path d="m9 6 6 6-6 6" />,
    reset: <path d="M4 10a8 8 0 1 1 1 7M4 4v6h6" />,
    download: <path d="M12 3v12m-4-4 4 4 4-4M5 16v5h14v-5" />,
    grid: <><rect x="4" y="4" width="6" height="6" rx="1" /><rect x="14" y="4" width="6" height="6" rx="1" /><rect x="4" y="14" width="6" height="6" rx="1" /><rect x="14" y="14" width="6" height="6" rx="1" /></>,
    wave: <path d="M2 12h3l3-8 5 16 3-8h6" />,
  };
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[name] || paths.grid}</svg>;
}

export function MathView({ tex, block = false }) {
  const html = useMemo(() => katex.renderToString(tex, {
    displayMode: block, throwOnError: false, trust: false, output: 'htmlAndMathml',
  }), [tex, block]);
  return <span className={`math ${block ? 'math-block' : ''}`} dangerouslySetInnerHTML={{ __html: html }} />;
}

export function MatrixView({ title, tex, data, precision = 5, accent = false }) {
  const [rowPage, setRowPage] = useState(0), [colPage, setColPage] = useState(0);
  const [inspect, setInspect] = useState(false), [cellRow, setCellRow] = useState(1), [cellCol, setCellCol] = useState(1);
  const matrix = Array.isArray(data[0]) ? data : data.map(value => [value]);
  const rows = matrix.length, cols = matrix[0].length, size = 8;
  const r = Math.min(rowPage, Math.floor((rows - 1) / size)) * size;
  const c = Math.min(colPage, Math.floor((cols - 1) / size)) * size;
  // Large Jacobians/LU factors expose every block, not just a cropped preview.
  const paged = rows > 10 || cols > 10;
  const visible = paged ? matrix.slice(r, r + size).map(row => row.slice(c, c + size)) : matrix;
  const row = Math.min(rows, Math.max(1, Math.trunc(cellRow) || 1)), col = Math.min(cols, Math.max(1, Math.trunc(cellCol) || 1));
  return <article className={`matrix-card ${accent ? 'accent' : ''}`}>
    <div className="matrix-heading"><div><span className="matrix-title">{title}</span><MathView tex={tex} /></div><span className="dimension">{rows} × {cols}</span></div>
    {paged && <div className="block-nav">
      <label>Рядки<select aria-label={`${title}: блок рядків`} value={Math.floor(r / size)} onChange={e => setRowPage(Number(e.target.value))}>{Array.from({ length: Math.ceil(rows / size) }, (_, i) => <option key={i} value={i}>{i * size + 1}–{Math.min(rows, (i + 1) * size)}</option>)}</select></label>
      <label>Стовпці<select aria-label={`${title}: блок стовпців`} value={Math.floor(c / size)} onChange={e => setColPage(Number(e.target.value))}>{Array.from({ length: Math.ceil(cols / size) }, (_, i) => <option key={i} value={i}>{i * size + 1}–{Math.min(cols, (i + 1) * size)}</option>)}</select></label>
      <span>Блок повної матриці</span>
    </div>}
    <div className="matrix-scroll" tabIndex="0" aria-label={`${title}: значення`}><MathView tex={matrixTex(visible, precision)} block /></div>
    <button className="text-button inspect-toggle" onClick={() => setInspect(value => !value)} aria-expanded={inspect}>Точне значення елемента <span>{inspect ? '−' : '+'}</span></button>
    {inspect && <div className="cell-inspector"><label>Рядок<input aria-label={`${title}: рядок`} type="number" min="1" max={rows} value={cellRow} onChange={e => setCellRow(Number(e.target.value))} /></label><label>Стовпець<input aria-label={`${title}: стовпець`} type="number" min="1" max={cols} value={cellCol} onChange={e => setCellCol(Number(e.target.value))} /></label><output>{matrix[row - 1][col - 1].toString()}</output></div>}
  </article>;
}

export function usePlayback(last, interval = 800, stride = 1, active = true) {
  const [position, setPosition] = useState(0), [playing, setPlaying] = useState(false), [speed, setSpeed] = useState(1);
  useEffect(() => {
    if (!playing || !active) return;
    const timer = setInterval(() => setPosition(value => Math.min(last, value + stride)), interval / speed);
    return () => clearInterval(timer);
  }, [playing, last, interval, speed, stride, active]);
  useEffect(() => { if (!active) setPlaying(false); }, [active]);
  useEffect(() => { if (position >= last) setPlaying(false); }, [position, last]);
  const seek = value => { setPlaying(false); setPosition(Math.max(0, Math.min(last, value))); };
  return { position, playing, speed, setSpeed, seek,
    toggle: () => { if (position >= last) setPosition(0); setPlaying(value => !value); },
    reset: () => seek(0) };
}

export function InspectorNav({ playback, last, label }) {
  return <div className="inspector-nav"><span>{label}</span><div>
    <button className="icon-button" aria-label="Попередній етап інспектора" disabled={playback.position === 0} onClick={() => playback.seek(playback.position - 1)}><Icon name="back" /></button>
    <button className="secondary" onClick={playback.toggle}><Icon name={playback.playing ? 'pause' : 'play'} />{playback.playing ? 'Пауза інспектора' : 'Відтворити кроки'}</button>
    <button className="icon-button" aria-label="Наступний етап інспектора" disabled={playback.position >= last} onClick={() => playback.seek(playback.position + 1)}><Icon name="next" /></button>
  </div></div>;
}

export function Transport({ playback, last, label, rangeLabel = 'Поточний крок' }) {
  const { position, playing, speed, setSpeed, seek, toggle } = playback;
  return <div className="transport">
    <div className="transport-top"><div className="transport-buttons">
      <button className="icon-button" aria-label="На початок" title="На початок" onClick={() => seek(0)}><Icon name="reset" /></button>
      <button className="icon-button" aria-label="Попередній крок" title="Попередній крок" disabled={position === 0} onClick={() => seek(position - 1)}><Icon name="back" /></button>
      <button className="play-button" disabled={last === 0} onClick={toggle}><Icon name={playing ? 'pause' : 'play'} />{playing ? 'Пауза' : 'Відтворити'}</button>
      <button className="icon-button" aria-label="Наступний крок" title="Наступний крок" disabled={position >= last} onClick={() => seek(position + 1)}><Icon name="next" /></button>
    </div><span className="transport-label">{label}</span><label className="speed-label">Швидкість<select aria-label="Швидкість відтворення" value={speed} onChange={e => setSpeed(Number(e.target.value))}>{[0.25, 0.5, 1, 2].map(value => <option key={value} value={value}>{value}×</option>)}</select></label></div>
    <input className="timeline" type="range" aria-label={rangeLabel} min="0" max={last} value={position} onChange={e => seek(Number(e.target.value))} />
  </div>;
}

export function LineChart({ series, cursor = null, xLabel = 'Ітерація', yLabel, log = false }) {
  const colors = ['#8fe7c5', '#9eabff', '#f6b77d'];
  const points = series.flatMap(item => item.points);
  const xs = points.map(point => point[0]), ys = points.map(point => log ? Math.log10(Math.max(point[1], 1e-18)) : point[1]);
  const xMin = Math.min(0, ...xs), xMax = Math.max(1, ...xs);
  let yMin = Math.min(0, ...ys), yMax = Math.max(0, ...ys);
  if (yMax - yMin < 1e-12) { yMin -= 0.5; yMax += 0.5; }
  const x = value => 66 + (value - xMin) / (xMax - xMin) * 564;
  const y = value => 24 + (yMax - (log ? Math.log10(Math.max(value, 1e-18)) : value)) / (yMax - yMin) * 154;
  return <div className="chart"><div className="chart-legend"><span>{yLabel}</span>{series.map((item, i) => <span key={item.name}><i style={{ background: colors[i % 3] }} />{item.name}</span>)}</div>
    <svg viewBox="0 0 660 214" role="img" aria-label={`${yLabel}; ${xLabel}`}>
      {[0,1,2,3,4].map(i => { const value = yMax - i / 4 * (yMax - yMin), top = 24 + i / 4 * 154; return <g key={i}><line x1="66" x2="630" y1={top} y2={top} className="chart-grid" /><text x="56" y={top + 4} textAnchor="end">{log ? `10^${value.toFixed(1)}` : value.toFixed(3)}</text><text x={66 + i / 4 * 564} y="198" textAnchor="middle">{(xMin + i / 4 * (xMax - xMin)).toFixed(1)}</text></g>; })}
      {series.map((item, i) => <polyline key={item.name} fill="none" stroke={colors[i % 3]} strokeWidth="2" strokeLinejoin="round" points={item.points.map(point => `${x(point[0])},${y(point[1])}`).join(' ')} />)}
      {cursor != null && <line x1={x(cursor)} x2={x(cursor)} y1="16" y2="184" stroke="#e9eeee" strokeDasharray="3 5" opacity=".7" />}
    </svg><span className="axis-caption">{xLabel}</span>
  </div>;
}

export function downloadJson(data, name) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }));
  const anchor = document.createElement('a'); anchor.href = url; anchor.download = name;
  document.body.appendChild(anchor); anchor.click(); anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function ExportButton({ data, name }) {
  const [open, setOpen] = useState(false);
  return <><button className="secondary" onClick={() => setOpen(true)}><Icon name="download" />JSON</button>{open && <ExportDialog data={data} name={name} onClose={() => setOpen(false)} />}</>;
}

function ExportDialog({ data, name, onClose }) {
  const dialog = useRef(null), text = useRef(null), titleId = useId();
  const [message, setMessage] = useState('Усі матриці та кроки без округлення відображення.');
  // Large matrix traces can contain hundreds of thousands of rows in indented JSON.
  // Keep every value while avoiding expensive multiline textarea layout.
  const json = useMemo(() => {
    const compact = JSON.stringify(data);
    return compact.length > 500000 ? compact : JSON.stringify(data, null, 2);
  }, [data]);
  useEffect(() => { dialog.current.showModal(); }, []);
  async function copy() {
    try { await navigator.clipboard.writeText(json); setMessage('JSON скопійовано.'); }
    catch { text.current.focus(); text.current.select(); setMessage('Текст виділено. Натисніть Ctrl+C, щоб скопіювати.'); }
  }
  return <dialog ref={dialog} className="export-dialog" aria-labelledby={titleId} onCancel={onClose} onClose={onClose}>
    <div className="panel-heading"><h2 id={titleId}>Експорт повної траси</h2><button className="secondary" onClick={onClose}>Закрити</button></div>
    <p>{name}</p>{json.length > 500000 && <p className="small">Велика траса показана у компактному JSON. Усі дані збережені.</p>}<textarea ref={text} aria-label="JSON повної траси" readOnly value={json} spellCheck="false" wrap="off" />
    <div className="export-actions"><button className="primary" onClick={copy}>Копіювати JSON</button><button className="secondary" onClick={() => { downloadJson(data,name); setMessage('Завантаження запитано. Якщо браузер не зберіг файл, скористайтеся копіюванням.'); }}><Icon name="download" />Завантажити файл</button></div><p role="status" className="small">{message}</p>
  </dialog>;
}

export async function experiment(name, parameters) {
  const response = await fetch(`/api/experiments/${name}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(parameters) });
  if (!response.headers.get('content-type')?.includes('application/json')) throw new Error('Немає відповіді API. Перевірте локальний сервер на порту 5187.');
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'Помилка обчислення.');
  return data;
}
