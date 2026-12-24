import { html, render, useEffect, useRef, useState } from 'preact'
import { Empty, Icon, Loading, num, pct } from './ui/components.js'
import { mountThemeSwitch } from './ui/theme-switch.js'

mountThemeSwitch(document.querySelector('#theme'), {compact: true})

const date = value => value.split('-').reverse().join('.')
const signed = value => (value > 0 ? '+' : '') + num(value, 3)
const names = {m0: 'M0', m1_counts: 'M1 counts', m1_full: 'M1 full'}
const name = id => names[id.slice(0, id.lastIndexOf('_'))]
const method = id => id.endsWith('ols') ? 'OLS' : 'Ridge'
const label = id => name(id) + ' · ' + method(id)
const group = id => id.startsWith('m0') ? 'История запасов'
  : id.startsWith('m1_counts') ? 'История и число новостей' : 'История, число и направление новостей'

async function request(path, options) {
  const response = await fetch(path, options)
  const data = await response.json()
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Проверьте значения полей')
  return data
}

function useData(path) {
  const [state, set] = useState({})
  const [revision, retry] = useState(0)
  useEffect(() => {
    const controller = new AbortController()
    request(path, {signal: controller.signal}).then(data => set({path, data})).catch(error => {
      if (!controller.signal.aborted) set({path, error})
    })
    return () => controller.abort()
  }, [path, revision])
  if (state.path !== path) return {}
  return {...state, retry: () => { set({}); retry(revision + 1) }}
}

function Pending({state}) {
  return html`<div class="card pending">
    ${state.error ? html`<div role="alert">Не удалось загрузить данные
      <button class="btn" onClick=${state.retry}>Повторить</button></div>`
      : html`<${Loading} rows=${4} />`}
  </div>`
}

function Plot({points, selected, pick}) {
  const ref = useRef()
  const [width, setWidth] = useState(680)
  const [hover, setHover] = useState(null)
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width))
    observer.observe(ref.current)
    return () => observer.disconnect()
  }, [])
  const height = width < 500 ? 174 : 240, left = 32, top = 14, bottom = height - 31
  const gap = (width - left - 12) / points.length
  const x = i => left + gap * (i + 0.5)
  const values = points.flatMap(p => [p.surprise_mmbbl, p.prediction])
  const min = Math.floor(Math.min(0,...values) / 5)
  const max = Math.ceil(Math.max(0,...values) / 5)
  const y = v => top + (max - v / 5) * (bottom - top) / (max - min)
  const ticks = width < 500 ? 3 : 6
  const index = points.findIndex(p => p.release_date === selected)
  const cursor = hover ?? index
  const point = points[cursor]
  const nearest = e => Math.min(points.length - 1, Math.max(0,
    Math.floor((e.clientX - ref.current.getBoundingClientRect().left - left) / gap)))
  const keys = {ArrowLeft: index - 1, ArrowRight: index + 1, Home: 0, End: points.length - 1}
  function keypress(e) {
    if (!Object.hasOwn(keys, e.key)) return
    e.preventDefault()
    setHover(null)
    pick(points[Math.max(0, Math.min(points.length - 1, keys[e.key]))].release_date)
  }
  return html`<div class="plot" ref=${ref} role="slider" tabIndex="0"
    aria-label="Неделя релиза EIA" aria-valuemin="1" aria-valuemax=${points.length}
    aria-valuenow=${index + 1} aria-valuetext=${date(selected)}
    onKeyDown=${keypress} onPointerLeave=${() => setHover(null)}
    onPointerMove=${e => { if (e.pointerType === 'mouse') setHover(nearest(e)) }}
    onClick=${e => { pick(points[nearest(e)].release_date); setHover(null) }}>
    <svg width="100%" height=${height} aria-hidden="true">
      ${Array.from({length:max-min+1}, (_,i) => (min+i)*5).map(n => html`<g>
        <line x1=${left} x2=${width - 8} y1=${y(n)} y2=${y(n)}
          stroke=${n ? 'var(--border)' : 'var(--border-control)'} stroke-dasharray=${n ? '3 3' : 'none'}/>
        <text x=${left - 8} y=${y(n)+4} text-anchor="end">${num(n)}</text>
      </g>`)}
      ${points.map((p,i) => html`<rect x=${x(i) - gap*.35} width=${gap*.7} rx="1.5"
        y=${Math.min(y(0), y(p.surprise_mmbbl))} height=${Math.abs(y(p.surprise_mmbbl)-y(0))}
        fill="var(--chart-1)" opacity=${cursor === i ? 1 : .68} />`)}
      <polyline fill="none" stroke="var(--chart-2)" stroke-linejoin="round" stroke-width="2.6"
        points=${points.map((p,i) => [x(i),y(p.prediction)].join(',')).join(' ')} />
      ${Array.from({length: ticks}, (_,i) => {
        const pos = Math.round(i*(points.length-1)/(ticks-1))
        const text = new Date(points[pos].release_date).toLocaleDateString('ru-RU',
          {month: 'short', year: '2-digit', timeZone: 'UTC'}).replace(' г.', '')
        return html`<text x=${x(pos)} y=${height - 6}
          text-anchor=${!i ? 'start' : i === ticks-1 ? 'end' : 'middle'}>${text}</text>`
      })}
      <line x1=${x(cursor)} x2=${x(cursor)} y1=${top} y2=${bottom}
        stroke="var(--text-muted)" stroke-dasharray="4 4"/>
      <circle cx=${x(cursor)} cy=${y(point.prediction)} r="4.5"
        stroke="var(--surface)" stroke-width="1.5" fill="var(--chart-2)" />
    </svg>
    ${hover !== null && html`<div class="tip" style=${{left:Math.min(width-174,Math.max(0,x(cursor)-86))}}>
      <b>${date(point.release_date)}</b>
      <span>Факт <b>${signed(point.surprise_mmbbl)}</b></span>
      <span>Прогноз <b>${signed(point.prediction)}</b></span>
    </div>`}
  </div>`
}

function Scenario({model, point}) {
  const [result, setResult] = useState(null)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const counts = model.features.includes('log_article_count')
  const full = model.features.includes('direction_mean')
  async function submit(event) {
    event.preventDefault()
    if (saving) return
    const values = new FormData(event.currentTarget)
    const input = {model: model.id, release_date: point.release_date}
    for (const [field, value] of values) {
      if (value !== '') input[field] = field === 'scored_share' ? Number(value) / 100 : Number(value)
    }
    setSaving(true)
    setError('')
    try {
      setResult(await request('/forward', {method:'POST',
        headers:{'Content-Type':'application/json'}, body:JSON.stringify(input)}))
    } catch (e) {
      setError(e instanceof TypeError ? 'Сервис недоступен' : e.message)
    } finally { setSaving(false) }
  }
  return html`<form onSubmit=${submit} onInput=${() => { setResult(null); setError('') }}>
    <div class="numbers" aria-live="polite">
      <div><span>${result ? 'Расчёт' : 'Прогноз'}</span><strong>${signed(result?.prediction ?? point.prediction)}</strong></div>
      <div><span>Факт</span><strong>${signed(point.surprise_mmbbl)}</strong></div>
    </div>
    ${counts ? html`<div class="controls">
      <label>Статей<input class="input" type="number" min="1" max="10000000"
        name="article_count" placeholder=${num(point.article_count)} disabled=${saving}/></label>
      <label>Оценено, %<input class="input" type="number" min="0" max="100" step="any"
        name="scored_share" placeholder=${num(100*point.scored_share,2)} disabled=${saving}/></label>
      ${full && html`<label class="direction">Среднее направление
        <input class="input" type="number" min="-1" max="1" step="any" name="direction_mean"
          placeholder=${num(point.direction_mean,5)} disabled=${saving}/></label>`}
    </div>` : html`<p class="muted">Изменения запасов и отклонения от консенсуса за четыре предыдущие недели</p>`}
    <button class="btn btn-primary" type="submit" disabled=${saving}>
      ${saving ? 'Расчёт…' : 'Рассчитать прогноз'}</button>
    ${result && html`<a class="saved" href="#history" role="status">Расчёт № ${result.id} в истории ↗</a>`}
    ${error && html`<p role="alert">${error}</p>`}
  </form>`
}

function Dashboard({id, release, chooseRelease}) {
  const state = useData('/experiments/' + id + '/metrics')
  if (!state.data) return html`<${Pending} state=${state}/>`
  const {points, experiment} = state.data
  const point = points.find(p => p.release_date === release) ?? points.at(-1)
  const index = points.indexOf(point)
  const arrow = (delta, text) => html`<button class="btn btn-ghost arrow"
    aria-label=${text} disabled=${!points[index+delta]} onClick=${() => chooseRelease(points[index+delta].release_date)}>
    <${Icon} name="chevron"/></button>`
  return html`<div class="dashboard">
    <section class="card chart">
      <div class="row"><h2>${label(id)}</h2>
        <div class="legend"><span>Факт</span><span>Прогноз</span></div></div>
      <p class="muted small">Отклонение от консенсуса, млн баррелей</p>
      <${Plot} points=${points} selected=${point.release_date} pick=${chooseRelease}/>
      <div class="metrics">
        <span>Верный знак <b>${pct(experiment.sign_accuracy*100,2)}</b></span>
        <span>MAE <b>${num(experiment.mae,4)}</b></span>
        <span>RMSE <b>${num(experiment.rmse,4)}</b></span>
      </div>
    </section>
    <section class="card setup">
      <div class="row"><h2>Релиз EIA</h2><span class="muted small">млн баррелей</span></div>
      <div class="date">
        ${arrow(-1,'Предыдущий релиз')}
        <select class="input" aria-label="Дата релиза" value=${point.release_date} onChange=${e => chooseRelease(e.target.value)}>
          ${[...points].reverse().map(p => html`<option value=${p.release_date}>${date(p.release_date)}</option>`)}
        </select>
        ${arrow(1,'Следующий релиз')}
      </div>
      <${Scenario} key=${id + point.release_date} model=${experiment} point=${point}/>
    </section>
  </div>`
}

function Comparison({id, choose}) {
  const [metric, sort] = useState('sign_accuracy')
  const state = useData('/models/compare?metric=' + metric)
  const header = (field, title) => html`<th aria-sort=${metric === field ? (field === 'sign_accuracy' ? 'descending' : 'ascending') : 'none'}>
    <button onClick=${() => sort(field)}>${title}
      ${metric === field && html`<${Icon} name=${field === 'sign_accuracy' ? 'down' : 'up'}/>`}
    </button></th>`
  return html`<section class="card comparison">
    <div class="row"><h2>Сравнение моделей</h2><span class="muted small">MAE и RMSE в млн баррелей</span></div>
    ${state.data ? html`<table><thead><tr><th>Модель</th><th class="features">Признаки</th>
      ${header('sign_accuracy','Верный знак')}${header('mae','MAE')}${header('rmse','RMSE')}</tr></thead>
      <tbody>${state.data.map(model => html`<tr key=${model.id} class=${model.id===id ? 'chosen' : ''}
        onClick=${() => {
          choose(model.id)
          if (innerWidth <= 900) document.querySelector('main').scrollIntoView()
        }}>
        <td><button class="choose" aria-pressed=${model.id === id}>
          <span class="radio"></span><span>${name(model.id)} <em>${method(model.id)}</em></span>
        </button></td>
        <td class="features">${group(model.id)}</td>
        <td><div class="accuracy"><span><i style=${{width: model.sign_accuracy*100+'%'}}></i></span>
          ${pct(100*model.sign_accuracy,2)}</div></td>
        <td>${num(model.mae,4)}</td><td>${num(model.rmse,4)}</td>
      </tr>`)}</tbody></table>` : html`<${Pending} state=${state}/>`}
  </section>`
}

function History({models}) {
  const [model, filter] = useState('')
  const [offset, setOffset] = useState(0)
  const state = useData(`/history?offset=${offset}&limit=10${model ? '&model='+model : ''}`)
  const page = state.data
  return html`<section class="card history">
    <div class="row"><h2>Расчёты</h2>
      <select class="input" aria-label="Фильтр по модели" value=${model}
        onChange=${e => {filter(e.target.value); setOffset(0)}}>
        <option value="">Все модели</option>
        ${models.map(m => html`<option value=${m.id}>${label(m.id)}</option>`)}
      </select>
    </div>
    ${!page ? html`<${Pending} state=${state}/>` : !page.total ?
      html`<${Empty} title="Расчётов пока нет" action=${html`<a href="#models">К моделям</a>`}/>` :
      html`<ul>${page.items.map(row => html`<li key=${row.id}>
        <div><b>№ ${row.id} · ${label(row.model)}</b><p class="muted">Релиз ${date(row.release_date)}</p></div>
        <div>${[
          row.article_count != null && num(row.article_count)+' статей',
          row.scored_share != null && pct(row.scored_share*100,2)+' оценено',
          row.direction_mean != null && 'Направление '+num(row.direction_mean,5)
        ].filter(Boolean).join(' · ') || 'Архивные данные'}</div>
        <div>Прогноз <b>${signed(row.prediction)}</b></div>
        <div>Факт <b>${signed(row.surprise_mmbbl)}</b></div>
      </li>`)}</ul>
      <div class="pager">
        <button class="btn" disabled=${!offset} onClick=${() => setOffset(offset-10)}>Назад</button>
        ${offset+1}–${offset+page.items.length} из ${page.total}
        <button class="btn" disabled=${offset+10>=page.total} onClick=${() => setOffset(offset+10)}>Далее</button>
      </div>`}
  </section>`
}

function App() {
  const [history, route] = useState(location.hash === '#history')
  const [id, choose] = useState('m1_counts_ols')
  const [release, chooseRelease] = useState('')
  const info = useData('/info')
  const models = useData('/experiments')
  useEffect(() => {
    function navigate() {
      route(location.hash === '#history')
      window.scrollTo(0,0)
    }
    window.addEventListener('hashchange', navigate)
    return () => window.removeEventListener('hashchange', navigate)
  }, [])
  useEffect(() => {
    for (const a of document.querySelectorAll('nav a[href^="#"]')) {
      if (a.hash === (history ? '#history' : '#models')) a.setAttribute('aria-current','page')
      else a.removeAttribute('aria-current')
    }
  }, [history])
  if (!info.data || !models.data) return html`<${Pending} state=${info.data ? models : info}/>`
  const data = info.data
  return html`<div class="title">
    <h1>${history ? 'История прогнозов' : 'Запасы нефти в США'}</h1>
    <p>${history ? 'Отклонение от консенсуса, млн баррелей' :
      `${data.test_weeks} недель · ${date(data.first_release)} — ${date(data.last_release)}`}</p>
  </div>
  ${history ? html`<${History} models=${models.data.items}/>` : html`
    <${Dashboard} id=${id} release=${release} chooseRelease=${chooseRelease}/>
    <${Comparison} id=${id} choose=${choose}/>
  `}`
}

render(html`<${App}/>`, document.querySelector('#main'))
