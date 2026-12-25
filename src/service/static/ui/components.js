// Общие компоненты системного фронта: Preact + htm без сборки.
// Демо приёмов и сборка «Рабочее место» берут детали отсюда — так же, как экраны продукта.
// Тексты предметной области (названия строк, менеджеры) здесь не живут: они в схеме и в components-demo.js.
import { html, useState, useEffect, useRef, useMemo, useCallback } from 'preact';
import { MINUS, NBSP, compact, num } from './format-core.js';

export { html };

// Числа по-русски — в format-core.js; здесь только реэкспорт для экранов.
export { compact, money, num, pct, thousands } from './format-core.js';

// ---------- Значки (только SVG, без эмодзи) ----------
// Интерфейсные значки 16 px — один набор, нарисован в коробке на сетке 16, заливкой currentColor.
// Знаки бренда (system/brand/*/icons/) тоньше и мельче в 16 px и рядом с этими выглядят чужими:
// они для пиктограмм в контенте (24 и 36 px), не для кнопок и навигации.
const PATHS = {
  up: 'M8 3l4.5 5H9.5v5h-3V8H3.5z',
  down: 'M8 13l-4.5-5h3V3h3v5h3z',
  check: 'M8 1a7 7 0 100 14A7 7 0 008 1zm3.3 5.2l-4.1 4.1a.8.8 0 01-1.1 0L4 8.2l1.1-1.1 1.5 1.5 3.6-3.5z',
  alert: 'M8 1.5l7 12.5H1zM7.2 6v4h1.6V6zm0 5.2v1.6h1.6v-1.6z',
  clock: 'M8 1a7 7 0 110 14A7 7 0 018 1zm0 1.6a5.4 5.4 0 100 10.8A5.4 5.4 0 008 2.6zM7.2 4h1.6v3.6l2.4 1.4-.8 1.4-3.2-1.9z',
  x: 'M3.5 4.6l1.1-1.1L8 6.9l3.4-3.4 1.1 1.1L9.1 8l3.4 3.4-1.1 1.1L8 9.1l-3.4 3.4-1.1-1.1L6.9 8z',
  search: 'M7 2a5 5 0 013.9 8.1l3 3-1.1 1.1-3-3A5 5 0 117 2zm0 1.6A3.4 3.4 0 107 10.4 3.4 3.4 0 007 3.6z',
  lock: 'M5 7V5a3 3 0 016 0v2h1v7H4V7zm1.6 0h2.8V5a1.4 1.4 0 00-2.8 0z',
  star: 'M8 1.5l2 4.2 4.6.6-3.4 3.2.9 4.5L8 11.8 3.9 14l.9-4.5L1.4 6.3 6 5.7z',
  home: 'M8 2l6 5v7h-4v-4H6v4H2V7z',
  list: 'M2 3h12v2H2zm0 4h12v2H2zm0 4h12v2H2z',
  chart: 'M2 13h12v1.5H2zM3 8h2v4H3zm4-4h2v8H7zm4 2h2v6h-2z',
  gear: 'M7 1h2l.4 1.9 1.3.6 1.7-1 1.4 1.4-1 1.7.6 1.3L15 7v2l-1.9.4-.6 1.3 1 1.7-1.4 1.4-1.7-1-1.3.6L9 15H7l-.4-1.9-1.3-.6-1.7 1-1.4-1.4 1-1.7-.6-1.3L1 9V7l1.9-.4.6-1.3-1-1.7 1.4-1.4 1.7 1 1.3-.6zm1 4.2a2.8 2.8 0 100 5.6 2.8 2.8 0 000-5.6z',
  edit: 'M12.1 1.5l2.4 2.4-8.9 8.9-3.3.9.9-3.3zM10.9 4.1l-6.6 6.6-.3 1.1 1.1-.3 6.6-6.6z',
  plus: 'M7.2 3h1.6v4.2H13v1.6H8.8V13H7.2V8.8H3V7.2h4.2z',
  more: 'M3 6.5a1.5 1.5 0 110 3 1.5 1.5 0 010-3zm5 0a1.5 1.5 0 110 3 1.5 1.5 0 010-3zm5 0a1.5 1.5 0 110 3 1.5 1.5 0 010-3z',
  chevron: 'M3.6 5.6L8 10l4.4-4.4 1.1 1.1L8 12.2 2.5 6.7z',
  download: 'M7.2 2h1.6v6.6l2.4-2.4 1.1 1.1L8 11.6 3.7 7.3l1.1-1.1 2.4 2.4zM3 12.4h10V14H3z',
  copy: 'M5 1h8a1 1 0 011 1v9h-1.6V2.6H5zM2 4h8a1 1 0 011 1v9a1 1 0 01-1 1H2a1 1 0 01-1-1V5a1 1 0 011-1zm.6 1.6v7.8h6.8V5.6z',
  upload: 'M8 2l4.3 4.3-1.1 1.1-2.4-2.4v6.6H7.2V5l-2.4 2.4-1.1-1.1zM3 12.4h10V14H3z',
  grip: 'M5.5 3a1.25 1.25 0 110 2.5 1.25 1.25 0 010-2.5zm5 0a1.25 1.25 0 110 2.5 1.25 1.25 0 010-2.5zM5.5 6.75a1.25 1.25 0 110 2.5 1.25 1.25 0 010-2.5zm5 0a1.25 1.25 0 110 2.5 1.25 1.25 0 010-2.5zM5.5 10.5a1.25 1.25 0 110 2.5 1.25 1.25 0 010-2.5zm5 0a1.25 1.25 0 110 2.5 1.25 1.25 0 010-2.5z',
  undo: 'M6 3L2 6.5 6 10V7.6h3.5a2.9 2.9 0 010 5.8H7V15h2.5a4.5 4.5 0 000-9H6z',
  redo: 'M10 3l4 3.5-4 3.5V7.6H6.5a2.9 2.9 0 000 5.8H9V15H6.5a4.5 4.5 0 010-9H10z',
  refresh: 'M8 2.5A5.5 5.5 0 1 0 13.5 8H11.9A3.9 3.9 0 1 1 8 4.1v1.7l3-2.5-3-2.5v1.7z',
};
export const Icon = ({ name }) =>
  html`<svg class="icon" viewBox="0 0 16 16" fill="currentColor" fill-rule="evenodd" aria-hidden="true"><path d=${PATHS[name]} /></svg>`;

// ---------- Статус: цвет + значок + слово ----------
const STATUS_ICON = { good: 'check', warn: 'alert', bad: 'alert', info: 'clock' };
export const Status = ({ kind, children }) =>
  html`<span class="status status-${kind}"><${Icon} name=${STATUS_ICON[kind]} />${children}</span>`;

// Изменение к прошлому периоду. goodWhen: 'up' — рост хорош, 'down' — хорошо снижение.
// «Лучше» — зелёный, «хуже» — оранжевый (DESIGN.md 12.5): красный занят критическим статусом.
export function Delta({ value, goodWhen = 'up', unit = '%', digits = 1 }) {
  if (value == null || Number.isNaN(value)) return html`<span class="muted">—</span>`;
  if (Math.abs(value) < 0.5 * 10 ** -digits) return html`<span class="status muted">без изменений</span>`;
  const up = value > 0;
  const good = up === (goodWhen === 'up');
  return html`<span class="status ${good ? 'status-good' : 'status-warn'}">
    <${Icon} name=${up ? 'up' : 'down'} />
    <span class="num">${(up ? '+' : MINUS) + num(Math.abs(value), digits)}${unit ? NBSP + unit : ''}</span>
    <span class="sr-only">${up ? 'рост' : 'снижение'}, ${good ? 'хорошо' : 'плохо'}</span></span>`;
}

export function Sparkline({ data, width = 112, height = 32, label }) {
  if (!data || data.length < 2) return null;
  const max = Math.max(...data), min = Math.min(...data), span = max - min || 1;
  const pts = data.map((v, i) => [2 + (i / (data.length - 1)) * (width - 4), height - 3 - ((v - min) / span) * (height - 6)]);
  const d = pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(' ');
  const [lx, ly] = pts[pts.length - 1];
  return html`<svg class="spark" width=${width} height=${height} viewBox="0 0 ${width} ${height}" role="img" aria-label=${label}>
    <path d=${d} fill="none" stroke="var(--icon)" stroke-width="1.5" stroke-linejoin="round" />
    <circle cx=${lx} cy=${ly} r="2.5" fill="var(--text)" /></svg>`;
}

// KPI: значение + период + сравнение + тренд. Без периода и сравнения цифра ничего не говорит.
export function Kpi({ label, value, format = compact, period, delta, goodWhen, compare, spark, bare = false }) {
  return html`<div class=${bare ? 'kpi card bare' : 'kpi card'}>
    <div class="kpi-top"><span class="kpi-label">${label}</span><span class="small muted">${period}</span></div>
    <div class="kpi-main"><span class="kpi-value num">${format(value)}</span>
      ${spark && html`<${Sparkline} data=${spark} label=${`Тренд за 12 месяцев: ${label}`} />`}</div>
    <div class="kpi-foot small"><${Delta} value=${delta} goodWhen=${goodWhen} /><span class="muted">${compare}</span></div>
  </div>`;
}

// ---------- Таблицы ----------
export function useSort(rows, initial = null) {
  const [sort, setSort] = useState(initial);
  const sorted = useMemo(() => {
    if (!sort) return rows;
    return [...rows].sort((a, b) => {
      const x = a[sort.key], y = b[sort.key];
      const r = typeof x === 'number' ? x - y : String(x).localeCompare(String(y), 'ru');
      return sort.dir === 'asc' ? r : -r;
    });
  }, [rows, sort]);
  const toggle = useCallback((key) =>
    setSort((s) => (s && s.key === key ? { key, dir: s.dir === 'asc' ? 'desc' : 'asc' } : { key, dir: 'desc' })), []);
  return [sorted, sort, toggle];
}

export function SortTh({ k, sort, onSort, children, numeric }) {
  const active = sort && sort.key === k;
  return html`<th class=${numeric ? 'th-num' : ''} aria-sort=${active ? (sort.dir === 'asc' ? 'ascending' : 'descending') : 'none'}>
    <button type="button" class="th-btn" onClick=${() => onSort(k)}>${children}
      <span class="th-arrow" aria-hidden="true">${active ? (sort.dir === 'asc' ? '↑' : '↓') : '↕'}</span></button></th>`;
}

// Правка в ячейке: Enter — сохранить, Esc — отменить. Оптимистично: значение видно сразу,
// при ошибке возвращаем старое и честно говорим, что не сохранилось.
export function EditableCell({ value, onSave, format = (v) => v, parse = (v) => v, label }) {
  const [edit, setEdit] = useState(false);
  const [draft, setDraft] = useState(String(value));
  const [state, setState] = useState('idle');
  const input = useRef(), button = useRef(), wasEditing = useRef(false), settled = useRef(false);
  useEffect(() => {
    if (!edit && wasEditing.current) button.current?.focus();
    wasEditing.current = edit;
  }, [edit]);
  // Enter/Esc убирают поле, браузер следом шлёт blur — второй раз не сохраняем.
  const commit = async () => {
    if (settled.current) return;
    settled.current = true;
    const next = parse(draft);
    setEdit(false);
    if (next === value) return;
    setState('saving');
    try { await onSave(next); setState('idle'); } catch { setState('error'); setDraft(String(value)); }
  };
  if (edit) {
    // Фокус — в момент появления поля, а не после отрисовки: первые нажатия не теряются.
    const grab = (el) => { input.current = el; if (el && document.activeElement !== el) { el.focus(); el.select(); } };
    return html`<input class="input cell-input num" ref=${grab} value=${draft} aria-label=${label}
      onInput=${(e) => setDraft(e.target.value)} onBlur=${commit}
      onKeyDown=${(e) => { if (e.key === 'Enter') commit(); if (e.key === 'Escape') { settled.current = true; setDraft(String(value)); setEdit(false); } }} />`;
  }
  return html`<button type="button" class="cell-edit num ${state}" ref=${button}
    onClick=${() => { settled.current = false; setDraft(String(value)); setState('idle'); setEdit(true); }} aria-label=${`${label}: ${format(value)}. Изменить`}>
    ${format(state === 'saving' ? parse(draft) : value)}
    ${state === 'error' && html` <${Status} kind="bad">не сохранилось<//>`}</button>`;
}

// ---------- Боковая панель деталей (как peek в Linear): страница остаётся рядом ----------
export function SidePanel({ open, title, onClose, children, footer }) {
  const heading = useRef();
  useEffect(() => { if (open) heading.current?.focus(); }, [open, title]);
  useEffect(() => {
    if (!open) return;
    // Открыт диалог поверх (палитра) — Esc закрывает его, а не панель.
    const onKey = (e) => { if (e.key === 'Escape' && !document.querySelector('dialog[open]')) onClose(); };
    addEventListener('keydown', onKey);
    return () => removeEventListener('keydown', onKey);
  }, [open, onClose]);
  return html`<aside class="panel ${open ? 'open' : ''}" inert=${!open} aria-label=${title}>
    <header class="panel-head"><h2 tabindex="-1" ref=${heading}>${title}</h2>
      <button class="btn btn-ghost btn-sm" type="button" onClick=${onClose} aria-label="Закрыть панель"><${Icon} name="x" /></button></header>
    <div class="panel-body">${children}</div>
    ${footer && html`<footer class="panel-foot">${footer}</footer>`}</aside>`;
}

// ---------- Палитра команд Ctrl+K на нативном <dialog>: фокус и Esc даёт браузер ----------
export function useHotkey(test, fn) {
  // И условие, и действие читаем из ref: иначе условие запомнит состояние первого рендера.
  const latest = useRef({ test, fn });
  latest.current = { test, fn };
  useEffect(() => {
    const onKey = (e) => { if (latest.current.test(e)) { e.preventDefault(); latest.current.fn(e); } };
    addEventListener('keydown', onKey);
    return () => removeEventListener('keydown', onKey);
  }, []);
}
export const isPaletteKey = (e) =>
  ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') || (e.key === '/' && !/input|textarea/i.test(e.target.tagName));

// texts — слова продукта поверх нейтральных: { placeholder, empty }.
const PALETTE_TEXTS = {
  placeholder: 'Экран, объект или действие…',
  empty: 'Ничего не нашлось. Попробуйте другое слово.',
};
export function CommandPalette({ open, onClose, items, onPick, texts }) {
  const t = { ...PALETTE_TEXTS, ...texts };
  const dialog = useRef();
  const [q, setQ] = useState('');
  const [active, setActive] = useState(0);
  useEffect(() => {
    const d = dialog.current;
    if (open && !d.open) { setQ(''); setActive(0); d.showModal(); }
    if (!open && d.open) d.close();
  }, [open]);
  const found = useMemo(() => {
    const words = q.trim().toLowerCase().split(/\s+/).filter(Boolean);
    const hay = (it) => `${it.title} ${it.hint || ''} ${it.group}`.toLowerCase();
    return items.filter((it) => words.every((w) => hay(it).includes(w))).slice(0, 8);
  }, [q, items]);
  const pick = (it) => { onClose(); onPick(it); };
  const onKey = (e) => {
    if (e.key === 'ArrowDown') { e.preventDefault(); setActive((i) => Math.min(found.length - 1, i + 1)); }
    if (e.key === 'ArrowUp') { e.preventDefault(); setActive((i) => Math.max(0, i - 1)); }
    if (e.key === 'Enter' && found[active]) { e.preventDefault(); pick(found[active]); }
  };
  return html`<dialog class="palette" ref=${dialog} onClose=${onClose} aria-label="Палитра команд"
      onClick=${(e) => { if (e.target === dialog.current) onClose(); }}>
    <div class="palette-search"><${Icon} name="search" />
      <input class="palette-input" role="combobox" aria-expanded="true" aria-controls="palette-list" autofocus
        aria-activedescendant=${found[active] ? `pal-${active}` : ''} aria-label="Поиск по экранам, объектам и действиям"
        placeholder=${t.placeholder} value=${q} onKeyDown=${onKey}
        onInput=${(e) => { setQ(e.target.value); setActive(0); }} /></div>
    <ul class="palette-list" id="palette-list" role="listbox">
      ${found.length ? found.map((it, n) => html`<li id=${`pal-${n}`} role="option" aria-selected=${n === active}
          class=${n === active ? 'on' : ''} onMouseMove=${() => setActive(n)} onClick=${() => pick(it)}>
          <span class="palette-group small muted">${it.group}</span><span>${it.title}</span><span class="small muted">${it.hint || ''}</span></li>`)
        : html`<li class="palette-empty muted">${t.empty}</li>`}</ul>
    <footer class="palette-foot small muted"><span class="kbd">↑</span><span class="kbd">↓</span> выбрать
      <span class="kbd">Enter</span> открыть <span class="kbd">Esc</span> закрыть</footer></dialog>`;
}

// ---------- Уведомления: успех уходит сам, ошибка остаётся; «Отменить» вместо «Вы уверены?» ----------
export function useToasts() {
  const [list, setList] = useState([]);
  const remove = useCallback((id) => setList((l) => l.filter((t) => t.id !== id)), []);
  // Не больше трёх; вытесняются только простые «готово» — ошибки и «Отменить» остаются.
  const push = useCallback((t) => setList((l) => {
    const next = [...l, { id: `${Date.now()}-${Math.random()}`, ...t }];
    while (next.length > 3) { const i = next.findIndex((x) => x.kind !== 'error' && !x.action); if (i < 0) break; next.splice(i, 1); }
    return next;
  }), []);
  return { list, push, remove };
}
function Toast({ t, remove }) {
  const [hold, setHold] = useState(false);
  useEffect(() => {
    if (t.kind === 'error' || hold) return;
    const id = setTimeout(() => remove(t.id), t.ms || 6000);
    return () => clearTimeout(id);
  }, [hold]);
  // onfocusin/onfocusout строчными: Preact вешает onFocusIn как событие «FocusIn», и оно не срабатывает.
  return html`<div class="toast ${t.kind === 'error' ? 'toast-error' : ''}" role=${t.kind === 'error' ? 'alert' : undefined}
      onMouseEnter=${() => setHold(true)} onMouseLeave=${() => setHold(false)}
      onfocusin=${() => setHold(true)} onfocusout=${() => setHold(false)}>
    ${t.kind === 'error' ? html`<${Icon} name="alert" />` : html`<${Icon} name="check" />`}
    <span class="toast-text">${t.text}</span>
    ${t.action && html`<button class="btn btn-sm toast-action" type="button" onClick=${() => { t.action.run(); remove(t.id); }}>${t.action.label}</button>`}
    <button class="btn btn-ghost btn-sm" type="button" aria-label="Закрыть уведомление" onClick=${() => remove(t.id)}><${Icon} name="x" /></button></div>`;
}
export const Toasts = ({ list, remove }) =>
  html`<div class="toasts" aria-live="polite">${list.map((t) => html`<${Toast} key=${t.id} t=${t} remove=${remove} />`)}</div>`;

// ---------- Состояния ----------
// До секунды ожидания ничего не показываем: мигающий скелетон хуже короткой паузы.
export function useDelayed(flag, ms = 1000) {
  const [show, setShow] = useState(false);
  useEffect(() => {
    if (!flag) { setShow(false); return; }
    const id = setTimeout(() => setShow(true), ms);
    return () => clearTimeout(id);
  }, [flag]);
  return show;
}
export const Loading = ({ rows = 5 }) => html`<div class="state-loading" role="status" aria-label="Загрузка данных">
  ${Array.from({ length: rows }, (_, i) => html`<div class="skeleton sk-row" style=${`width:${92 - (i % 3) * 14}%`}></div>`)}</div>`;
export const Empty = ({ title, text, action }) => html`<div class="state">
  <div class="state-title">${title}</div><p class="muted">${text}</p>${action}</div>`;
export const Failed = ({ text, code, onRetry }) => html`<div class="state" role="alert">
  <${Status} kind="bad">Не удалось загрузить данные<//><p class="muted">${text}</p>
  <div class="state-actions"><button class="btn" type="button" onClick=${onRetry}>Повторить</button>
    <span class="small muted">Код для поддержки: <span class="num">${code}</span></span></div></div>`;
// texts — слова продукта поверх нейтральных: { title, body(what, owner), request, requested }.
const NO_ACCESS_TEXTS = {
  title: 'Нет доступа',
  body: (what, owner) => `Раздел «${what}» открыт по роли. Доступ выдаёт ${owner}.`,
  request: 'Запросить доступ',
  requested: 'Запрос отправлен — ответ придёт на почту',
};
export const NoAccess = ({ what, owner, requested, onRequest, texts }) => {
  const t = { ...NO_ACCESS_TEXTS, ...texts };
  return html`<div class="state">
  <span class="status status-info"><${Icon} name="lock" />${t.title}</span>
  <p class="muted">${t.body(what, owner)}</p>
  <div class="state-actions">${requested
    ? html`<${Status} kind="good">${t.requested}<//>`
    : html`<button class="btn btn-primary" type="button" onClick=${onRequest}>${t.request}</button>`}</div></div>`;
};

// ---------- График на ECharts: цвета — из токенов, движение короткое ----------
// Без кэша: после смены темы вернёт уже новое значение. Что перерисовать, решает useThemeTick.
export function token(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
// Счётчик смен темы: переключатель клиента (client/_client/theme-switch.js) шлёт на document событие themechange.
// У системной зоны переключателя нет, событие не приходит, счётчик стоит на нуле.
export function useThemeTick() {
  const [tick, setTick] = useState(0);
  useEffect(() => {
    const on = () => setTick((n) => n + 1);
    document.addEventListener('themechange', on);
    return () => document.removeEventListener('themechange', on);
  }, []);
  return tick;
}
// Холст ECharts не наследует CSS: шрифт бренда передаём явно, и всему тексту, и подсказке.
function withBrandFont(option) {
  const font = { fontFamily: token('--font') };
  return {
    ...option,
    textStyle: { ...font, ...option.textStyle },
    ...(option.tooltip && { tooltip: { ...option.tooltip, textStyle: { ...font, ...option.tooltip.textStyle } } }),
  };
}
// option — объект или функция (token) => объект: функция вызывается заново при смене темы, и цвета перечитываются.
// Объект с уже подставленными цветами сам не обновится; такой график страница пересобирает по useThemeTick().
export function EChart({ option, height = 280, label }) {
  const box = useRef(), chart = useRef(), last = useRef();
  const theme = useThemeTick();
  useEffect(() => {
    chart.current = window.echarts.init(box.current, null, { renderer: 'canvas' });
    const ro = new ResizeObserver(() => chart.current.resize());
    ro.observe(box.current);
    // font-display: swap — холст мог нарисоваться системным шрифтом до загрузки шрифта темы; сам он не перерисуется.
    const redraw = () => { if (last.current) chart.current.setOption({ ...last.current, animation: false }, true); };
    document.fonts.addEventListener('loadingdone', redraw);
    return () => { document.fonts.removeEventListener('loadingdone', redraw); ro.disconnect(); chart.current.dispose(); };
  }, []);
  useEffect(() => {
    const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
    const resolved = typeof option === 'function' ? option(token) : option;
    last.current = withBrandFont({ animation: !reduce, animationDuration: 300, animationDurationUpdate: 200, ...resolved });
    chart.current.setOption(last.current, true);
  }, [option, theme]);
  return html`<div class="echart" ref=${box} style=${`height:${height}px`} role="img" aria-label=${label}></div>`;
}
