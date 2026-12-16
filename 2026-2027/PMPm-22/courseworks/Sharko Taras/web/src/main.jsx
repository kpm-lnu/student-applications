import React, { useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Icon } from './components';
import { NewtonLab } from './NewtonLab';
import { MechanicalLab } from './MechanicalLab';
import { ProjectionLab } from './ProjectionLab';
import './style.css';

function App() {
  const [mode, setMode] = useState('projection');
  const titles = { projection: ['Проекції. Від базису до розв’язку.', 'Рівняння Сильвестра · простори Крилова · контроль кожного кроку.'], newton: ['Всередині методу Ньютона', 'Від матричного рівняння до кожного чисельного кроку.'], mechanical: ['Динаміка механічної системи', 'Три маси. Чотири пружини. Повна траєкторія руху.'] };
  return <div className="app-shell">
    <aside className="rail" aria-label="Режими лабораторії"><div className="brand-mark">M<span>·</span></div>
      <button className={`rail-button ${mode === 'projection' ? 'selected' : ''}`} aria-label="Проекції Сильвестра" title="Проекції Сильвестра" onClick={() => setMode('projection')}><Icon name="grid" size={21} /></button>
      <button className={`rail-button ${mode === 'newton' ? 'selected' : ''}`} aria-label="Метод Ньютона" title="Метод Ньютона" onClick={() => setMode('newton')}><Icon name="grid" size={21} /></button>
      <button className={`rail-button ${mode === 'mechanical' ? 'selected' : ''}`} aria-label="Механічна симуляція" title="Механічна симуляція" onClick={() => setMode('mechanical')}><Icon name="wave" size={23} /></button>
      <span className="rail-bottom">F#</span>
    </aside>
    <div className="workspace"><header className="topbar"><div className="wordmark">MATRIX <span>/ LAB</span></div><div className="topbar-meta"><span className="status-dot" />Локальний стенд<span className="divider" />ПМПм-22 · 2026</div></header>
      <main><div className="page-heading"><div><p className="eyebrow">ОБЧИСЛЮВАЛЬНА ЛАБОРАТОРІЯ / ПРОЕКЦІЙНІ МЕТОДИ</p><h1>{titles[mode][0]}</h1><p>{titles[mode][1]}</p></div><span className="version-tag">RESEARCH BUILD <b>03</b></span></div>
      <nav className="mode-tabs" aria-label="Експерименти"><button className={mode === 'projection' ? 'active' : ''} onClick={() => setMode('projection')}><Icon name="grid" />Проекції Сильвестра<span>01</span></button><button className={mode === 'newton' ? 'active' : ''} onClick={() => setMode('newton')}><Icon name="grid" />Матричне рівняння<span>02</span></button><button className={mode === 'mechanical' ? 'active' : ''} onClick={() => setMode('mechanical')}><Icon name="wave" />Механічна симуляція<span>03</span></button></nav>
      <div hidden={mode !== 'projection'}><ProjectionLab active={mode === 'projection'} /></div>
      <div hidden={mode !== 'newton'}><NewtonLab active={mode === 'newton'} /></div>
      <div hidden={mode !== 'mechanical'}><MechanicalLab active={mode === 'mechanical'} /></div>
      <footer><span>F# ENGINE <b>→</b> C# API <b>→</b> REACT</span><span>Синтетичні контрольні дані · не лабораторні вимірювання</span></footer></main>
    </div>
  </div>;
}

createRoot(document.getElementById('root')).render(<App />);
