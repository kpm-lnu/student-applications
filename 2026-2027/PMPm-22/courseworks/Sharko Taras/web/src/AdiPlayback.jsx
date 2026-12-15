import React from 'react';
import { LineChart, MathView, MatrixView, Transport, usePlayback } from './components';

export function AdiPlayback({ result, precision, active }) {
  const adi = result.comparison.adi;
  const history = adi.history;
  const playback = usePlayback(history.length, 800, 1, active);
  const k = playback.position;
  const step = history[k - 1];
  const residual = step?.relativeResidual ?? result.initialRelativeResidual;
  const points = [[0, result.initialRelativeResidual], ...history.map(s => [s.iteration, s.relativeResidual])];

  function jump(event) {
    event.preventDefault();
    playback.seek(Number(event.currentTarget.elements.iteration.value));
  }

  return <section className="panel playback-panel" aria-label="Кроки ADI">
    <div className="panel-heading"><h2>{k === 0 ? 'ADI. Початкове наближення' : 'ADI. Ітерація ' + k}</h2>
      <span className="caption">Зсув p = {adi.shift}</span>
    </div>
    <div className="metrics">
      <div><span>Завершено ітерацій</span><strong>{k}<small> / {history.length}</small></strong></div>
      <div><span>Нормована нев’язка</span><strong>{residual.toExponential(3)}</strong></div>
      <div><span>Допуск</span><strong>{result.request.tolerance.toExponential()}</strong></div>
    </div>
    <Transport playback={playback} last={history.length} label={'Ітерація ' + k} rangeLabel="Ітерація ADI" />
    <form className="adi-jump" onSubmit={jump}>
      <label>Перейти до ітерації<input name="iteration" type="number" min="0" max={history.length} step="1" required defaultValue="1" /></label>
      <button className="secondary" type="submit">Перейти</button>
      {history.length > 500 && <button className="secondary" type="button" onClick={() => playback.seek(500)}>Ітерація 500</button>}
      <button className="secondary" type="button" onClick={() => playback.seek(history.length)}>Остання ітерація ({history.length})</button>
    </form>
    <LineChart log cursor={k} xLabel="Ітерація ADI" yLabel="Логарифмічна шкала" series={[
      { name: 'Нормована нев’язка', points },
      { name: 'Допуск', points: [[0, result.request.tolerance], [history.length, result.request.tolerance]] },
    ]} />
    {step ? <>
      <p>На першому півкроці обчислюємо проміжну матрицю, на другому отримуємо наближення й перевіряємо нев’язку.</p>
      <div className="formula-strip"><MathView block tex={result.request.exampleId === 'energy-3'
        ? String.raw`(A+pI)x_{k-1/2}=e_1+px_{k-1},\qquad x_k=2x_{k-1/2}-x_{k-1}`
        : String.raw`\begin{aligned}(A+pI)X_{k-1/2}&=C-X_{k-1}(B-pI)\\X_k(B+pI)&=C-(A-pI)X_{k-1/2}\end{aligned}`} /></div>
      <div className="matrix-grid">
        <MatrixView title="Перший півкрок" tex="X_{k-1/2}" data={step.half} precision={precision} />
        <MatrixView title="Другий півкрок" tex="X_k" data={step.solution} precision={precision} accent />
        <MatrixView title="Нев’язка після обох півкроків" tex="R_k=AX_k+X_kB-C" data={step.residualMatrix} precision={precision} />
      </div>
    </> : <>
      <div className="formula-strip"><MathView tex="X_0=0,\qquad R_0=-C" /></div>
      <MatrixView title="Початкова нев’язка" tex="R_0" data={result.c.map(row => row.map(x => -x))} precision={precision} />
    </>}
  </section>;
}
