// Переключатель темы «светлая / тёмная / как в системе» (architecture.md 3.5).
// Без зависимостей, работает на любой странице. Режим читаем с <html data-theme> (его ставит theme-init.js),
// пишем в localStorage по ключу из <html data-theme-key>. При смене режима и при смене темы ОС
// в режиме «как в системе» на document уходит themechange: { detail: { mode, theme } }.
const root = document.documentElement;
const dark = matchMedia('(prefers-color-scheme: dark)');
const MODES = [
  { mode: 'light', word: 'Светлая', title: 'Светлая', icon: '<circle cx="12" cy="12" r="4"/><path d="M12 2.5V5M12 19v2.5M2.5 12H5M19 12h2.5M5.3 5.3l1.8 1.8M16.9 16.9l1.8 1.8M5.3 18.7l1.8-1.8M16.9 7.1l1.8-1.8"/>' },
  { mode: 'dark', word: 'Тёмная', title: 'Тёмная', icon: '<path d="M20 14.5A8.5 8.5 0 0 1 9.5 4 8.5 8.5 0 1 0 20 14.5z"/>' },
  { mode: 'system', word: 'Система', title: 'Как в системе', icon: '<rect x="3" y="4.5" width="18" height="12" rx="2"/><path d="M8 20.5h8M12 16.5v4"/>' },
];

const getMode = () => root.getAttribute('data-theme') ?? 'system';
const currentTheme = () => (getMode() === 'system' ? (dark.matches ? 'dark' : 'light') : getMode());

function announce() {
  document.dispatchEvent(new CustomEvent('themechange', { detail: { mode: getMode(), theme: currentTheme() } }));
}

export function setMode(mode) {
  if (!MODES.some((m) => m.mode === mode)) throw new Error(`setMode: неизвестный режим «${mode}»`);
  if (mode === 'system') root.removeAttribute('data-theme');
  else root.setAttribute('data-theme', mode);
  try {
    const key = root.getAttribute('data-theme-key');
    if (mode === 'system') localStorage.removeItem(key);
    else localStorage.setItem(key, mode);
  } catch { /* хранилище закрыто: тема меняется до перезагрузки */ }
  announce();
}

// Режим «как в системе»: ОС сменила тему на лету.
dark.addEventListener('change', () => { if (getMode() === 'system') announce(); });

// compact: подписи прячутся визуально, остаются для скринридера (шапка на телефоне).
export function mountThemeSwitch(el, { compact = false } = {}) {
  el.classList.add('theme-switch');
  el.classList.toggle('is-compact', compact);
  el.setAttribute('role', 'group');
  el.setAttribute('aria-label', 'Тема оформления');
  el.replaceChildren(...MODES.map(({ mode, word, title, icon }) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.dataset.mode = mode;
    b.title = title;
    b.innerHTML = `<svg class="ts-icon" viewBox="0 0 24 24" aria-hidden="true">${icon}</svg><span class="ts-label">${word}</span>`;
    b.addEventListener('click', () => setMode(mode));
    return b;
  }));
  const sync = () => el.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.mode === getMode())));
  sync();
  document.addEventListener('themechange', sync);
  return () => document.removeEventListener('themechange', sync);
}
