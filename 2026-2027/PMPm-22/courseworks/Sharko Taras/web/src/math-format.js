export function numberTex(value, precision = 5) {
  if (!Number.isFinite(value)) return '\\text{—}';
  if (value === 0) return '0';
  const rounded = Number(value.toPrecision(precision));
  if (Math.abs(rounded) < 0.001 || Math.abs(rounded) >= 10000) {
    const [mantissa, exponent] = rounded.toExponential(precision - 1).split('e');
    return `${Number(mantissa)}\\!\\cdot\\!10^{${Number(exponent)}}`;
  }
  return String(rounded);
}

export function matrixTex(matrix, precision = 5) {
  return `\\begin{bmatrix}${matrix.map(row => row.map(value => numberTex(value, precision)).join(' & ')).join(' \\\\ ')}\\end{bmatrix}`;
}

export const phases = [
  { title: 'Обчислюємо нев’язку', short: 'Нев’язка', tex: 'F(X_k)=AX_k^2+BX_k+C' },
  { title: 'Будуємо лінійну систему', short: 'Лінеаризація', tex: 'J_k=I\\otimes(AX_k+B)+X_k^T\\otimes A,\\quad PJ_k=LU' },
  { title: 'Знаходимо поправку', short: 'Поправка', tex: 'Ly=P b,\\quad U\\,\\mathrm{vec}(H_k)=y,\\quad b=-\\mathrm{vec}(F(X_k))' },
  { title: 'Оновлюємо наближення', short: 'Оновлення', tex: 'X_{k+1}=X_k+H_k' },
];

export const mechanicalFormulas = {
  motion: 'M\\ddot q+D\\dot q+Kq=f(t)',
  energy: 'E=\\tfrac12 v^TMv+\\tfrac12 q^TKq',
  step: 'a_j=M^{-1}(f_j-Dv_j-Kq_j),\\quad v_{j+1}=v_j+h a_j,\\quad q_{j+1}=q_j+h v_{j+1}',
};
