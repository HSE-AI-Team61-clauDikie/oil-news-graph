// Ставит тему до первого рендера: подключается в <head> первым, до стилей (architecture.md 3.5).
// Классический скрипт без зависимостей. Продукт задаётся атрибутом: <script src="…" data-product="polka">,
// ключ хранения — «polka-theme». ?theme=light|dark — режим на одну загрузку без записи (кадры и сравнение),
// ?glass=off — показать запасной вариант стекла.
(function () {
  var root = document.documentElement;
  var script = document.currentScript;
  var product = (script && script.getAttribute('data-product')) || 'client';
  var key = product + '-theme';
  var query = location.search;
  root.setAttribute('data-theme-key', key);
  try {
    var forced = /[?&]theme=(light|dark)(&|$)/.exec(query);
    var saved = forced ? forced[1] : localStorage.getItem(key);
    if (saved === 'light' || saved === 'dark') root.setAttribute('data-theme', saved);
  } catch (e) { /* хранилище закрыто: режим «как в системе» */ }
  // Слабое устройство без стекла. shortcut: порог 4 ГБ / 4 ядра взят из брифа, уточнить замером на реальных устройствах
  var memory = navigator.deviceMemory;
  var cores = navigator.hardwareConcurrency;
  if (/[?&]glass=off(&|$)/.test(query) || (memory && memory <= 4) || (cores && cores <= 4)) root.setAttribute('data-glass', 'off');
})();
