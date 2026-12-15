export const rationalBasisTex = '\\begin{aligned}M_A&=(A+\\sigma I)^{-1},\\quad M_B=(B^T+\\sigma I)^{-1}\\\\V_k&=\\operatorname{orth}[F,M_AF,\\ldots,M_A^{k-1}F]\\\\W_k&=\\operatorname{orth}[G,M_BG,\\ldots,M_B^{k-1}G]\\end{aligned}';
export const projectionPhases = [
  { name: 'Базиси', tex: 'V_k=\\operatorname{orth}[F,AF,\\ldots,A^{k-1}F],\\quad W_k=\\operatorname{orth}[G,B^TG,\\ldots,(B^T)^{k-1}G]' },
  { name: 'Проєкція', tex: 'H_k=V_k^TAV_k,\\quad J_k=W_k^TBW_k,\\quad D_k=V_k^TCW_k' },
  { name: 'Мала задача', tex: 'H_kY_k+Y_kJ_k=D_k,\\quad (I_s\\otimes H_k+J_k^T\\otimes I_r)\\operatorname{vec}(Y_k)=\\operatorname{vec}(D_k)' },
  { name: 'Перевірка', tex: 'X_k=V_kY_kW_k^T,\\quad R_k=AX_k+X_kB-C,\\quad V_k^TR_kW_k\\approx0' },
];
