// Общие чистые помощники ядра: числа по-русски, неразрывный пробел, минус, двузначные числа, кодирование
// частей адреса. Без импортов и DOM: components.js, forms-core.js и остальные берут их отсюда.

export const NBSP = ' ';
export const MINUS = '−';
export const pad = (n) => String(n).padStart(2, '0');
export const enc = encodeURIComponent;

// ---------- Числа по-русски ----------
// Intl ставит неразрывный пробел между разрядами, но минус — дефисом; меняем на «−».
export function num(v, digits = 0) {
  return new Intl.NumberFormat('ru-RU', { minimumFractionDigits: digits, maximumFractionDigits: digits })
    .format(v).replace('-', MINUS);
}
// Крупные числа: не больше 3–4 значащих цифр — 1 284 000 → «1,28 млн».
export function compact(v) {
  const a = Math.abs(v);
  const [div, unit] = a >= 1e9 ? [1e9, 'млрд'] : a >= 1e6 ? [1e6, 'млн'] : a >= 1e4 ? [1e3, 'тыс.'] : [1, ''];
  if (div === 1) return num(v);
  const x = a / div;
  // До 3–4 значащих цифр и без хвостовых нулей: «18,4 тыс.», «25 тыс.», «1,28 млрд».
  const digits = x >= 100 ? 0 : x >= 10 ? 1 : 2;
  // 999 700 округляется до «1 000 тыс.» — переходим на следующую единицу: «1 млн».
  if (Math.round(x * 10 ** digits) / 10 ** digits >= 1000 && div < 1e9) return compact(Math.sign(v) * div * 1000);
  return new Intl.NumberFormat('ru-RU', { maximumFractionDigits: digits }).format(v / div).replace('-', MINUS) + NBSP + unit;
}
export const pct = (v, digits = 1) => num(v, digits) + NBSP + '%';
export const money = (v) => compact(v) + NBSP + '₽';
// Подписи оси — в одной единице на всю ось, иначе «5 000» соседствует с «10 тыс.».
export const thousands = (v) => (v ? num(v / 1000, Number.isInteger(v / 1000) ? 0 : 1) + NBSP + 'тыс.' : '0');
