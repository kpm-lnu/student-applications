import React, { useId, useState } from 'react';
import './krylov-basis.css';

const colors = ['#8fe7c5', '#ada9ff'];

function BasisPlane({ matrix, symbol, selected }) {
  const id = useId();
  return <svg className="basis-plane" viewBox="-1.35 -1.3 2.7 2.6" role="img" aria-label={`Вектори базису ${symbol} на координатній площині`}>
    <circle r="1" fill="none" stroke="#34444f" strokeWidth=".012" />
    <path d="M-1.14 0H1.16 M0 1.14V-1.16" stroke="#617381" strokeWidth=".012" />
    <g fill="#aebcc6" fontSize=".13"><text x="1.12" y=".17">x₁</text><text x=".05" y="-1.13">x₂</text></g>
    {matrix[0].map((_, j) => {
      const x = matrix[0][j], y = -matrix[1][j];
      const marker = `${id}-${j}`;
      return <g key={j} fill={colors[j]} opacity={j === selected ? 1 : 0.66}>
        <defs><marker id={marker} viewBox="0 0 8 8" markerWidth="5" markerHeight="5" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8Z" /></marker></defs>
        <line x1="0" y1="0" x2={x} y2={y} stroke={colors[j]} strokeWidth=".032" markerEnd={`url(#${marker})`} />
        <text x={1.12 * x} y={1.12 * y + 0.045} textAnchor="middle" fontSize=".14">{symbol}{j+1}</text>
      </g>;
    })}
  </svg>;
}

function BasisPanel({ title, symbol, matrix, previousSize }) {
  const count = matrix[0].length;
  const [selected, setSelected] = useState(count - 1);
  const added = count - previousSize;
  return <article className="basis-panel">
    <h3>{title}</h3>
    <p>Розмірність {previousSize} → {count}. {added ? `Додано векторів: ${added}.` : 'Нових незалежних векторів немає.'}</p>
    <label>Базисний вектор
      <select value={selected} onChange={e => setSelected(Number(e.target.value))}>
        {matrix[0].map((_, j) => <option key={j} value={j}>{symbol}{j+1}{j >= previousSize ? ' (новий)' : ''}</option>)}
      </select>
    </label>
    {matrix.length === 2 && <BasisPlane matrix={matrix} symbol={symbol} selected={selected} />}
    <ol className="basis-coordinates" aria-label={`Координати ${symbol}${selected + 1}`}>
      {matrix.map((row, i) => {
        const value = row[selected];
        const width = Math.min(1, Math.abs(value)) * 50;
        return <li key={i} title={String(value)}>
          <span>x<sub>{i+1}</sub></span>
          <span className="basis-track" aria-hidden="true"><i style={{
            left: `${value < 0 ? 50 - width : 50}%`,
            width: `${width}%`,
            background: value < 0 ? colors[1] : colors[0],
          }} /></span>
          <output>{Number(value.toPrecision(5))}</output>
        </li>;
      })}
    </ol>
  </article>;
}

export function KrylovBasisView({ step, previous }) {
  return <section aria-label="Базиси Крилова" className="basis-view">
    <h2>Як зростають простори Крилова</h2>
    <div className="basis-panels">
      <BasisPanel key={`v-${step.iteration}`} title="Стовпці наближення · V" symbol="v" matrix={step.v} previousSize={previous?.leftDimension ?? 0} />
      <BasisPanel key={`w-${step.iteration}`} title="Транспоновані рядки · W" symbol="w" matrix={step.w} previousSize={previous?.rightDimension ?? 0} />
    </div>
  </section>;
}
