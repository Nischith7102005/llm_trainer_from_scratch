'use strict';

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const icon = (name, extra = '') => `<svg class="icon ${extra}" aria-hidden="true"><use href="#i-${name}"/></svg>`;
const esc = (value = '') => String(value).replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
const number = value => Number(value || 0).toLocaleString('en-US');
const compact = value => value >= 100000 ? `${(value / 1e6).toFixed(2).replace(/\.00$/, '')}M` : value >= 1000 ? `${(value / 1000).toFixed(1).replace(/\.0$/, '')}K` : String(value || 0);
const bytes = value => value < 1024 ? `${value || 0} B` : value < 1024 * 1024 ? `${(value / 1024).toFixed(1)} KB` : value < 1024 * 1024 * 1024 ? `${(value / (1024 * 1024)).toFixed(1)} MB` : `${(value / (1024 * 1024 * 1024)).toFixed(2)} GB`;
const duration = value => { const s = Math.floor(value || 0); const h = Math.floor(s / 3600); const m = Math.floor((s % 3600) / 60); return h ? `${h}:${String(m).padStart(2,'0')}:${String(s % 60).padStart(2,'0')}` : `${String(m).padStart(2,'0')}:${String(s % 60).padStart(2,'0')}`; };
const timeAgo = value => { if (!value) return 'just now'; const diff = Math.max(0, (Date.now() - new Date(value).getTime()) / 1000); if (diff < 60) return 'just now'; if (diff < 3600) return `${Math.floor(diff / 60)}m ago`; if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`; return `${Math.floor(diff / 86400)}d ago`; };

let state = null;
let view = 'overview';
let fileFilter = 'all';
let fileSearch = '';
let busy = false;
let toastTimer;
let signatures = {};
const validViews = ['overview','dataset','training','playground','exports','settings'];
const viewLabels = {overview:'Overview',dataset:'Dataset',training:'Training',playground:'Playground',exports:'Exports',settings:'Settings'};

async function api(path, options = {}) {
  const response = await fetch(path, {headers: options.body instanceof FormData ? {} : {'Content-Type':'application/json'}, ...options});
  let data;
  try { data = await response.json(); } catch { data = {}; }
  if (!response.ok) {
    const detail = data.detail;
    const message = Array.isArray(detail) ? detail.map(x => x.msg || x.message).join(', ') : typeof detail === 'string' ? detail : `Request failed (${response.status})`;
    throw new Error(message);
  }
  return data;
}

function toast(message, type = 'success') {
  const el = $('#toast');
  el.innerHTML = `${icon(type === 'error' ? 'info' : type === 'info' ? 'info' : 'check')}<span>${esc(message)}</span>`;
  el.className = `toast ${type}`;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 4200);
}

function heading(title, description, eyebrow = '', action = '') {
  return `<div class="page-heading"><div>${eyebrow ? `<div class="eyebrow">${icon('spark')}${esc(eyebrow)}</div>` : ''}<h1>${esc(title)}</h1><p>${esc(description)}</p></div><div class="heading-actions">${action}</div></div>`;
}

function workflow() {
  return `<div class="workflow"><div class="workflow-step active" data-workflow="data"><span class="step-number">01</span><span><strong>Add your data</strong><small>Text, images, and ideas.</small></span>${icon('chevron')}</div><div class="workflow-step" data-workflow="train"><span class="step-number">02</span><span><strong>Train from scratch</strong><small>Make it learn from you.</small></span>${icon('chevron')}</div><div class="workflow-step" data-workflow="export"><span class="step-number">03</span><span><strong>Export &amp; chat</strong><small>Take your model anywhere.</small></span>${icon('chevron')}</div></div>`;
}

function metrics() {
  return `<div class="metrics-grid"><div class="metric-card"><div class="metric-top"><span class="metric-icon">${icon('database')}</span>Dataset files</div><div class="metric-value" data-metric="files">0</div><div class="metric-sub" data-metric-sub="files">0 text · 0 images</div></div><div class="metric-card"><div class="metric-top"><span class="metric-icon">${icon('file')}</span>Training tokens</div><div class="metric-value" data-metric="tokens">0</div><div class="metric-sub">Byte-level tokenizer</div></div><div class="metric-card"><div class="metric-top"><span class="metric-icon">${icon('activity')}</span>Training steps</div><div class="metric-value"><span data-metric="steps">0</span><span class="metric-unit" data-metric-unit="steps">/ 1,000</span></div><div class="metric-sub" data-metric-sub="steps">Ready when you are</div></div><div class="metric-card"><div class="metric-top"><span class="metric-icon">${icon('chip')}</span>Model size</div><div class="metric-value" data-metric="parameters">0.44M</div><div class="metric-sub" data-metric-sub="parameters">Tiny · 2 layers</div></div></div>`;
}

function datasetPanel(full = false) {
  return `<section class="panel dataset-panel"><div class="panel-head"><div class="panel-title">${icon('database')}<h2>Training data</h2><span class="badge" data-count-badge>0 files</span></div><button class="text-button" data-action="browse">${icon('plus')}Add files</button></div><div class="panel-body"><div class="drop-zone" data-drop tabindex="0" role="button" aria-label="Upload training files"><span class="upload-icon">${icon('upload')}</span><strong>Drop your files here</strong><p>or <span>browse files</span> on your computer</p><div class="formats"><span>TXT</span><span>MD</span><span>CSV</span><span>JSON</span><span>PNG</span><span>JPG</span><span>WEBP</span></div></div><div class="dataset-note">${icon('info')}<span>Images learn from captions. Add a matching <button data-action="help">.txt file</button> or edit a caption.</span></div>${full ? `<div class="dataset-tools"><div class="search">${icon('search')}<input class="text-input" id="dataset-search" placeholder="Search files…" value="${esc(fileSearch)}" aria-label="Search files"></div><div class="filter-buttons"><button data-filter="all" class="${fileFilter === 'all' ? 'active' : ''}">All</button><button data-filter="text" class="${fileFilter === 'text' ? 'active' : ''}">Text</button><button data-filter="image" class="${fileFilter === 'image' ? 'active' : ''}">Images</button></div></div>` : ''}<div class="file-list" data-file-list data-full="${full}"></div></div><div class="dataset-footer"><span>${icon('shield')}<span data-dataset-size>0 B / 200 MB</span></span><button class="text-button muted" data-action="${full ? 'clear-files' : 'dataset'}" data-dataset-footer>${full ? 'Clear all' : 'Manage dataset'} ${icon('arrow')}</button></div></section>`;
}

function hardwareSummary() {
  return `<div class="hardware-summary" data-hardware-summary>${icon('chip')}<span data-hardware-summary-text></span><button class="text-button muted" data-view="settings" title="View detected CPU, GPU, and effective training settings">Details</button></div>`;
}

function hardwarePanel() {
  return `<section class="panel hardware-panel" id="hardware-details"><div class="panel-head"><div class="panel-title">${icon('chip')}<h2>Hardware &amp; performance</h2><span class="badge lime">LOCAL</span></div></div><div class="panel-body"><dl class="hardware-list"><div><dt>CPU</dt><dd data-hardware-cpu></dd></div><div><dt>Available cores</dt><dd data-hardware-cores></dd></div><div><dt>Memory</dt><dd data-hardware-memory></dd></div><div><dt>GPU</dt><dd data-hardware-gpu></dd></div><div><dt>Effective setup</dt><dd data-hardware-plan></dd></div><div><dt>Recommendation</dt><dd data-hardware-recommendation></dd></div></dl><p class="hardware-note" data-hardware-note></p></div></section>`;
}

function configPanel() {
  const c = state.config;
  return `<section class="panel config-panel"><div class="panel-head"><div class="panel-title">${icon('sliders')}<h2>Training setup</h2></div><button class="text-button muted" data-action="defaults" title="Restore default settings">${icon('refresh')}Defaults</button></div><div class="panel-body"><div class="field-label"><span>Model size</span><span class="muted">From scratch</span></div><div class="segmented" aria-label="Model size"><button data-preset="tiny" class="${c.preset === 'tiny' ? 'active' : ''}">${icon('spark')}Tiny</button><button data-preset="small" class="${c.preset === 'small' ? 'active' : ''}">Small</button><button data-preset="medium" class="${c.preset === 'medium' ? 'active' : ''}">Medium</button></div><div class="model-description" data-model-description></div><div class="fields-grid"><label class="field"><span class="field-label">Context length</span><select data-config="context" aria-label="Context length">${[64,128,256,512].map(n => `<option value="${n}" ${c.context === n ? 'selected' : ''}>${n} tokens</option>`).join('')}</select></label><label class="field"><span class="field-label">Training steps</span><input type="number" data-config="steps" min="1" max="100000" value="${c.steps}" aria-label="Training steps"></label><label class="field"><span class="field-label">Batch size</span><select data-config="batch_size" aria-label="Batch size"><option value="auto" ${c.batch_size === 'auto' ? 'selected' : ''}>Auto (recommended)</option>${[1,2,4,8,16,32].map(n => `<option value="${n}" ${c.batch_size === n ? 'selected' : ''}>${n}</option>`).join('')}</select></label><label class="field"><span class="field-label">Learning rate</span><input type="number" data-config="learning_rate" min="0.00001" max="0.05" step="0.00001" value="${c.learning_rate}" aria-label="Learning rate"></label></div><details class="advanced"><summary>${icon('chevron')}Advanced settings</summary><div class="fields-grid"><label class="field"><span class="field-label">Random seed</span><input type="number" data-config="seed" min="0" max="2147483647" value="${c.seed}" aria-label="Random seed"></label><label class="field"><span class="field-label">Save every</span><input type="number" data-config="checkpoint_every" min="1" max="10000" value="${c.checkpoint_every}" aria-label="Checkpoint interval"></label><label class="field"><span class="field-label">Device</span><select data-config="device" aria-label="Training device"><option value="auto" ${c.device === 'auto' ? 'selected' : ''}>Auto (recommended)</option><option value="cpu" ${c.device === 'cpu' ? 'selected' : ''}>CPU</option><option value="cuda" ${c.device === 'cuda' ? 'selected' : ''} ${state.hardware.cuda ? '' : 'disabled'}>CUDA</option><option value="mps" ${c.device === 'mps' ? 'selected' : ''} ${state.hardware.mps ? '' : 'disabled'}>Apple MPS</option></select></label><label class="field"><span class="field-label">Hardware</span><input value="${esc(state.hardware.name)}" disabled aria-label="Detected hardware"></label></div></details>${hardwareSummary()}<div class="training-action"><button class="button primary full" data-action="train" id="train-button">${icon('play')}<span>Start training</span></button><p class="training-hint" data-training-hint>Add data to start training.</p></div></div></section>`;
}

function monitorPanel() {
  return `<section class="panel monitor-panel"><div class="panel-head"><div class="panel-title">${icon('activity')}<h2>Training progress</h2><span class="badge" data-status-badge>Idle</span></div><span class="live-label" data-live><span class="status-dot"></span><span>Waiting for data</span></span></div><div class="panel-body"><div class="training-stats"><div class="training-stat"><span>Loss</span><strong data-loss>—</strong></div><div class="training-stat"><span>Tokens seen</span><strong data-tokens>0</strong></div><div class="training-stat"><span>Elapsed</span><strong data-elapsed>00:00</strong></div></div><div class="chart"><svg id="loss-chart" viewBox="0 0 600 130" preserveAspectRatio="none" aria-label="Training loss chart" role="img"><defs><linearGradient id="chart-fill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#d5fa7a" stop-opacity=".22"/><stop offset="100%" stop-color="#d5fa7a" stop-opacity="0"/></linearGradient></defs><g stroke="#243247" stroke-width="1" stroke-dasharray="3 5"><path d="M0 12H600M0 42H600M0 72H600M0 102H600"/><path d="M0 0V130M120 0V130M240 0V130M360 0V130M480 0V130M600 0V130"/></g><path data-chart-area fill="url(#chart-fill)" d=""/><path data-chart-path fill="none" stroke="#d5fa7a" stroke-width="2.3" vector-effect="non-scaling-stroke" d=""/><circle data-chart-point cx="0" cy="0" r="3" fill="#d5fa7a" hidden/></svg><div class="chart-empty" data-chart-empty>${icon('activity')}<strong>Waiting for your first step</strong><span>Your training curve will appear here.</span></div></div><div class="chart-axis"><span>0</span><span data-chart-axis>steps</span></div><div class="progress-row"><span><strong data-progress-step>0</strong> / <span data-progress-target>1,000</span> steps</span><strong data-progress-percent>0%</strong></div><div class="progress-track"><div class="progress-fill" data-progress-fill></div></div><div class="monitor-footer">${icon('shield')}<span data-checkpoint-note>Autosaves every 100 steps.</span></div></div></section>`;
}

function exportPanel() {
  return `<section class="panel export-panel"><div class="panel-head"><div class="panel-title">${icon('box')}<h2>Make it portable</h2></div><span class="badge lime">GGUF</span></div><div class="panel-body"><div class="export-visual"><div class="gguf-icon"><svg viewBox="0 0 48 54" aria-hidden="true"><path d="M10 2h19l10 10v34a5 5 0 0 1-5 5H10a5 5 0 0 1-5-5V7a5 5 0 0 1 5-5Z" fill="#233320" stroke="#6d8b45" stroke-width="1.5"/><path d="M29 2v10h10" fill="none" stroke="#6d8b45" stroke-width="1.5"/><path d="M13 22h17M13 27h12" stroke="#8eb65e" stroke-width="1.5" stroke-linecap="round"/></svg><span>.gguf</span></div><div><strong>Your model, out in the world.</strong><p>Export your trained text model for local chat apps. No cloud. No lock-in.</p></div></div><button class="button primary full" data-action="export" data-export-button>${icon('download')}<span>Convert to GGUF</span></button><p class="export-note" data-export-note>Train at least one step to unlock export.</p><div class="compatibility">${icon('check')}llama.cpp · LM Studio · Ollama</div><div data-export-link></div></div></section>`;
}

function activityPanel() {
  return `<section class="panel activity-panel"><div class="panel-head"><div class="panel-title">${icon('clock')}<h2>Recent activity</h2></div><span class="badge">LOCAL</span></div><div class="panel-body"><div class="activity-list" id="activity-list"></div></div></section>`;
}

function infoCard(title, content, symbol = 'info') {
  return `<section class="panel info-card">${icon(symbol)}<h3>${esc(title)}</h3>${content}</section>`;
}

function renderView() {
  const main = $('#view');
  const newRun = `<button class="button secondary" data-action="reset">${icon('plus')}New run</button>`;
  if (view === 'overview') {
    main.innerHTML = heading('Your data. Your model.', 'Train a language model from scratch, entirely on your machine.', 'MAKE SOMETHING THAT’S YOURS', newRun) + workflow() + metrics() + `<div class="dashboard-grid">${datasetPanel()}${configPanel()}${monitorPanel()}${exportPanel()}</div>${activityPanel()}`;
  } else if (view === 'dataset') {
    main.innerHTML = heading('Good models start with good data.', 'Upload text and images. Add captions to give your images meaning.', 'YOUR TRAINING DATA', `<button class="button primary" data-action="browse">${icon('plus')}Add files</button>`) + `<div class="page-grid">${datasetPanel(true)}<div>${infoCard('Make your dataset yours.', '<p>Text files are trained as-is using a reversible UTF-8 byte tokenizer. Images are trained with a small visual encoder initialized from scratch.</p><ul><li>Pair <code>cat.jpg</code> with <code>cat.txt</code> or <code>cat.caption.txt</code>.</li><li>Or click an image to add a caption manually.</li><li>Without a caption, the filename is used as a weak label.</li></ul>', 'image')}${infoCard('Keep it local.', '<p>Files are saved in <code>workspace/uploads/</code>. The app never uploads them to a cloud service.</p><p>Maximum: 20 MB per file and 200 MB total.</p>', 'shield')}</div></div>`;
  } else if (view === 'training') {
    main.innerHTML = heading('A little better, every step.', 'Watch your model learn. Pause, resume, and pick up exactly where you left off.', 'TRAINING STUDIO', newRun) + `<div class="training-page-grid"><div>${monitorPanel()}${activityPanel()}</div>${configPanel()}</div>`;
  } else if (view === 'playground') {
    main.innerHTML = heading('Meet what you made.', 'Try your model locally. It’s a raw completion model, not an instruction-tuned assistant.', 'PLAYGROUND', `<button class="button secondary" data-action="clear-chat">${icon('trash')}Clear chat</button>`) + `<div class="playground-grid"><section class="panel chat-panel"><div class="panel-head"><div class="panel-title">${icon('message')}<h2>Model playground</h2></div><span class="badge" data-chat-status>Not trained</span></div><div class="chat-messages" id="chat-messages"></div><div class="chat-compose"><textarea id="chat-prompt" placeholder="Give your model something to continue…" aria-label="Chat prompt"></textarea><div class="chat-compose-actions"><small>Enter to send · Shift + Enter for a new line</small><button class="button primary" data-action="send-chat" id="send-chat">${icon('send')}Send</button></div></div></section><div>${infoCard('Small models need a lot of data.', '<p>Training from scratch is real, but a tiny model won’t behave like a commercial chatbot. Early outputs may be noisy. More varied, well-written data and more steps help.</p><p>Try training on examples formatted as <code>User: …\nAssistant: …</code> for better chat behavior.</p>', 'spark')}${infoCard('Try a prompt', '<p>These are just starting points. The model continues your text.</p><div class="suggestions"><button data-prompt="Once upon a time">Once upon a time</button><button data-prompt="Hello, my name is">Hello, my name is</button><button data-prompt="The future of">The future of</button></div>', 'message')}</div></div>`;
  } else if (view === 'exports') {
    main.innerHTML = heading('Take your model with you.', 'Download a real GGUF file and use it in compatible local chat apps.', 'MODEL EXPORTS') + `<div class="page-grid"><section class="panel"><div class="panel-head"><div class="panel-title">${icon('box')}<h2>Your exports</h2><span class="badge" data-count-badge-exports>0 files</span></div></div><div class="panel-body"><div class="exports-list" id="exports-list"></div></div></section><div>${exportPanel()}${infoCard('What’s inside?', '<p>Exports contain the trained text decoder in F32 GGUF format, plus a reversible byte tokenizer. The optional image encoder remains in the resumable checkpoint.</p><p>Use a recent llama.cpp, LM Studio, or Ollama version that supports Llama GGUF models.</p>', 'chip')}</div></div>`;
  } else if (view === 'settings') {
    main.innerHTML = heading('Make yourself at home.', 'Project details, training preferences, and local storage.', 'SETTINGS') + `<div class="settings-grid"><div><section class="panel"><div class="panel-head"><div class="panel-title">${icon('folder')}<h2>Project</h2></div></div><div class="panel-body"><label class="field"><span class="field-label">Project name</span><input id="project-name-input" class="text-input" maxlength="80" value="${esc(state.project.name)}" aria-label="Project name"></label><button class="button primary" data-action="save-project">${icon('check')}Save project</button></div></section>${hardwarePanel()}<section class="panel info-card"><div>${icon('shield')}<h3>Local storage</h3><p>Uploads, SQLite state, checkpoints, and exports are saved under <code>workspace/</code>. Keep this folder to preserve your progress.</p><p>Hardware: <strong data-hardware>${esc(state.hardware.name)}</strong>. No model or data is downloaded from a cloud service.</p></div></section><section class="panel danger-zone"><div class="panel-head"><div class="panel-title">${icon('trash')}<h2>Reset training</h2></div></div><div class="panel-body"><p class="panel-description">Start fresh with random weights. Your uploaded files and exported models are kept.</p><button class="button danger" data-action="reset">${icon('refresh')}Reset training</button></div></section></div>${configPanel()}</div>`;
  }
  signatures = {};
  updateDynamic();
}

function navigate(next, changeHash = true) {
  if (!validViews.includes(next)) next = 'overview';
  view = next;
  if (changeHash && location.hash !== `#${view}`) history.pushState(null, '', `#${view}`);
  try { localStorage.setItem('forge.view', view); } catch {}
  $$('.nav-item').forEach(el => el.classList.toggle('active', el.dataset.view === view));
  $('#breadcrumb').textContent = viewLabels[view];
  $('#sidebar').classList.remove('open');
  if (state) renderView();
  window.scrollTo({top:0, behavior:'instant'});
}

function renderFiles() {
  const container = $('[data-file-list]');
  if (!container || !state) return;
  const full = container.dataset.full === 'true';
  let files = state.files;
  if (full && fileFilter !== 'all') files = files.filter(f => f.kind === fileFilter);
  if (full && fileSearch) files = files.filter(f => `${f.name} ${f.caption}`.toLowerCase().includes(fileSearch.toLowerCase()));
  if (!full) files = files.slice(0, 4);
  if (!files.length) {
    container.innerHTML = `<div class="file-empty">${icon('file')}<div><strong>${state.files.length ? 'No matching files' : 'No files yet'}</strong><small>${state.files.length ? 'Try another search or filter.' : 'Your uploaded files will appear here.'}</small></div></div>`;
    return;
  }
  container.innerHTML = files.map(file => `<div class="file-row"><span class="file-icon ${file.kind === 'image' ? 'image' : ''}">${file.kind === 'image' ? `<img src="/api/files/${file.id}/preview?thumbnail=true" alt="" loading="lazy">` : icon('file')}</span><div class="file-info"><button data-action="file-detail" data-id="${file.id}" title="${esc(file.name)}">${esc(file.name)}</button><small>${bytes(file.size)} · ${file.kind === 'image' ? `${esc(file.caption_source === 'manual' ? 'Caption added' : file.caption_source === 'sidecar' ? 'Caption from text file' : file.caption_source === 'ocr' ? 'Caption from OCR' : 'Filename caption')}` : `${number(file.tokens)} tokens`}</small></div>${file.kind === 'image' ? `<button class="icon-button" data-action="file-detail" data-id="${file.id}" title="Edit caption" aria-label="Edit caption for ${esc(file.name)}">${icon('sliders')}</button>` : ''}<button class="icon-button" data-action="delete-file" data-id="${file.id}" title="Remove file" aria-label="Remove ${esc(file.name)}">${icon('trash')}</button></div>`).join('');
}

function renderActivity() {
  const container = $('#activity-list');
  if (!container || !state) return;
  const events = state.events.slice(0, view === 'training' ? 10 : 4);
  container.innerHTML = events.length ? events.map(e => `<div class="activity-row ${esc(e.kind)}"><span class="activity-dot"></span><span title="${esc(e.message)}">${esc(e.message)}</span><time title="${esc(e.created_at)}">${timeAgo(e.created_at)}</time></div>`).join('') : '<div class="file-empty"><span>No activity yet.</span></div>';
}

function renderExports() {
  const container = $('#exports-list');
  if (!container || !state) return;
  if (!state.exports.length) {
    container.innerHTML = `<div class="empty-page">${icon('box')}<strong>No exports yet</strong><p>Train your model, then convert it to a GGUF file. Your exports will be saved here.</p><button class="button secondary" data-action="training">${icon('play')}Go to training</button></div>`;
    return;
  }
  container.innerHTML = state.exports.map(e => `<div class="export-row"><span class="file-icon">${icon('box')}</span><div class="file-info"><button data-action="download" data-id="${e.id}" title="${esc(e.name)}">${esc(e.name)}</button><small>${bytes(e.size)} · Step ${number(e.step)} · ${timeAgo(e.created_at)}</small></div><a class="button secondary small" href="/api/exports/${e.id}/download" download>${icon('download')}Download</a></div>`).join('');
}

function renderChat() {
  const container = $('#chat-messages');
  if (!container || !state) return;
  if (!state.chat.length) {
    container.innerHTML = `<div class="chat-empty">${icon('message')}<strong>Say something. See what happens.</strong><p>Your model’s responses will appear here. Train and save a checkpoint to get started.</p></div>`;
    return;
  }
  container.innerHTML = state.chat.map(m => `<div class="chat-message ${m.role}"><small>${m.role === 'user' ? 'You' : 'Your model'}</small>${esc(m.content)}</div>`).join('');
  container.scrollTop = container.scrollHeight;
}

function renderChart() {
  const path = $('[data-chart-path]');
  const area = $('[data-chart-area]');
  const empty = $('[data-chart-empty]');
  const point = $('[data-chart-point]');
  if (!path || !state) return;
  const metrics = state.metrics;
  if (!metrics.length) {
    path.setAttribute('d', ''); area.setAttribute('d', ''); empty.hidden = false; point.setAttribute('hidden', '');
    $('[data-chart-axis]').textContent = 'steps';
    return;
  }
  empty.hidden = true;
  const sampled = metrics.length > 100 ? metrics.filter((_, i) => i % Math.ceil(metrics.length / 100) === 0 || i === metrics.length - 1) : metrics;
  const values = sampled.map(m => m.loss);
  const min = Math.min(...values), max = Math.max(...values);
  const range = Math.max(.1, max - min);
  const xMax = Math.max(1, sampled[sampled.length - 1].step);
  const points = sampled.map(m => [8 + ((m.step / xMax) * 584), 115 - ((m.loss - min) / range) * 95]);
  const d = points.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ');
  path.setAttribute('d', d);
  area.setAttribute('d', `${d} L${points[points.length - 1][0]},130 L${points[0][0]},130 Z`);
  point.removeAttribute('hidden'); point.setAttribute('cx', points[points.length - 1][0]); point.setAttribute('cy', points[points.length - 1][1]);
  $('[data-chart-axis]').textContent = `${number(xMax)} steps`;
}

function updateHardware() {
  const h = state.hardware, e = state.execution || {backend:'cpu',cpu_threads:1,batch_size:state.config.batch_size,precision:'fp32',recommended_preset:'tiny'}, cpu = h.cpu_info || {}, memory = h.memory || {};
  const set = (selector, value) => $$(selector).forEach(el => { if (el.textContent !== value) el.textContent = value; });
  const blocked = !h.cuda && !h.mps && h.nvidia_driver?.gpus?.length ? h.nvidia_driver.gpus.join(' / ') : null;
  const gpu = h.gpus?.length ? h.gpus.map(g => `${g.name}${g.total ? ` · ${g.available == null ? bytes(g.total) : `${bytes(g.available)} free / ${bytes(g.total)}`}` : ''}`).join(' / ') : h.mps ? 'Apple Silicon (shared memory)' : blocked ? `${blocked} — found by the NVIDIA driver, but not usable by this PyTorch build (${h.torch?.version || 'unknown'}).` : 'Not detected — CPU training is available.';
  const cores = `${number(cpu.available_cores || 1)} available${cpu.logical_cores ? ` / ${number(cpu.logical_cores)} logical` : ''}${cpu.physical_cores ? ` · ${number(cpu.physical_cores)} physical` : ''}${cpu.quota ? ` · quota ${cpu.quota.toFixed(2)}` : ''}`;
  const ram = memory.total ? `${memory.available == null ? '' : `${bytes(memory.available)} available / `}${bytes(memory.total)} total${memory.limit ? ' · container limit' : ''}` : 'Not available';
  const device = e.backend === 'cuda' ? `CUDA${e.gpu_index == null ? '' : `:${e.gpu_index}`}` : e.backend === 'mps' ? 'Apple MPS' : 'CPU';
  const accumulation = e.accumulation_steps > 1 ? ` · microbatch ${e.micro_batch_size} × ${e.accumulation_steps}` : '';
  const plan = `${device} · ${e.cpu_threads} CPU thread${e.cpu_threads === 1 ? '' : 's'} · batch ${e.batch_size}${e.automatic_batch ? ' (auto)' : ''}${accumulation} · ${(e.precision || 'fp32').toUpperCase()}`;
  const recommended = e.recommended_preset || 'tiny';
  const recommendation = `${recommended[0].toUpperCase() + recommended.slice(1)} is recommended for this hardware.`;
  const summary = `CPU: ${cpu.available_cores || 1} core${cpu.available_cores === 1 ? '' : 's'}${memory.available ? ` · ${bytes(memory.available)} RAM` : ''} · ${h.cuda ? `GPU: ${(h.gpus || []).find(g => g.index === h.gpu_index)?.name || 'CUDA'}` : h.mps ? 'GPU: Apple Silicon' : blocked ? 'GPU found but not usable yet' : 'No GPU detected'}`;
  set('[data-hardware-summary-text]', summary);
  set('[data-hardware-cpu]', `${cpu.name || 'CPU'}${cpu.architecture ? ` · ${cpu.architecture}` : ''}`);
  set('[data-hardware-cores]', cores);
  set('[data-hardware-memory]', ram);
  set('[data-hardware-gpu]', gpu);
  set('[data-hardware-plan]', plan);
  set('[data-hardware-recommendation]', recommendation);
  set('[data-hardware-note]', e.note || h.hint || 'Auto prefers CUDA, then Apple MPS, then CPU. A GPU is optional; low-memory systems use smaller batches.');
  $$('[data-hardware-note]').forEach(el => el.classList.toggle('warning', Boolean(h.hint && !e.note)));
  $$('[data-hardware-summary]').forEach(el => { el.title = `${cpu.name || 'CPU'} · ${cores} · ${ram} · ${gpu} · ${plan}`; });
  $$('[data-hardware]').forEach(el => { if (el.textContent !== h.name) el.textContent = h.name; });
}

function updateDynamic() {
  if (!state) return;
  const t = state.training, c = state.config, s = state.stats;
  updateHardware();
  const running = ['running','pausing'].includes(t.status);
  const hasModel = t.step > 0;
  $('#workspace-name').textContent = state.project.name;
  $$('[data-count="files"]').forEach(el => el.textContent = number(s.files));
  $$('[data-count="exports"]').forEach(el => el.textContent = number(state.exports.length));
  $$('[data-count-badge]').forEach(el => el.textContent = `${number(s.files)} file${s.files === 1 ? '' : 's'}`);
  $$('[data-count-badge-exports]').forEach(el => el.textContent = `${number(state.exports.length)} file${state.exports.length === 1 ? '' : 's'}`);
  $$('[data-training-dot]').forEach(el => el.hidden = !running);
  $$('[data-action="browse"], [data-action="delete-file"]').forEach(el => el.disabled = running);
  $$('[data-drop]').forEach(el => el.setAttribute('aria-disabled', String(running)));
  $$('[data-metric="files"]').forEach(el => el.textContent = number(s.files));
  $$('[data-metric-sub="files"]').forEach(el => el.textContent = `${number(s.text)} text · ${number(s.images)} images`);
  $$('[data-metric="tokens"]').forEach(el => el.textContent = number(s.tokens));
  $$('[data-metric="steps"]').forEach(el => el.textContent = number(t.step));
  $$('[data-metric-unit="steps"]').forEach(el => el.textContent = `/ ${number(c.steps)}`);
  $$('[data-metric-sub="steps"]').forEach(el => el.textContent = t.status === 'running' ? 'Learning from your data' : t.status === 'paused' ? 'Checkpoint saved' : t.status === 'completed' ? 'Target reached' : t.status === 'failed' ? 'Check the training error' : 'Ready when you are');
  $$('[data-metric="parameters"]').forEach(el => el.textContent = compact(state.parameters));
  $$('[data-metric-sub="parameters"]').forEach(el => el.textContent = `${c.preset[0].toUpperCase() + c.preset.slice(1)} · ${state.presets[c.preset].layers} layers`);
  $$('[data-dataset-size]').forEach(el => el.textContent = `${bytes(s.bytes)} / 200 MB`);
  $$('[data-dataset-footer]').forEach(el => { if (view === 'dataset') el.disabled = !s.files || running; });
  $$('[data-workflow]').forEach(el => { const stage = el.dataset.workflow; const done = stage === 'data' ? s.files > 0 : stage === 'train' ? hasModel : state.exports.length > 0; const active = stage === 'data' ? !s.files : stage === 'train' ? s.files > 0 && !hasModel : hasModel && !state.exports.length; el.classList.toggle('done', done); el.classList.toggle('active', active); });
  $$('[data-preset]').forEach(el => { el.classList.toggle('active', el.dataset.preset === c.preset); el.disabled = running || hasModel; });
  $$('[data-model-description]').forEach(el => el.textContent = `${compact(state.parameters)} parameters · ${state.presets[c.preset].layers} layers · ${state.presets[c.preset].dim} dimensions`);
  $$('[data-config]').forEach(el => { const key = el.dataset.config; if (document.activeElement !== el) el.value = c[key]; el.disabled = running || (hasModel && ['context','seed'].includes(key)); });
  const statusLabels = {idle:'Idle',running:'Training',pausing:'Saving…',paused:'Paused',completed:'Completed',failed:'Failed'};
  $$('[data-status-badge]').forEach(el => { el.textContent = statusLabels[t.status] || 'Idle'; el.className = `badge ${t.status === 'running' || t.status === 'completed' ? 'lime' : t.status === 'paused' || t.status === 'pausing' ? 'orange' : t.status === 'failed' ? 'red' : ''}`; });
  $$('[data-live]').forEach(el => { el.classList.toggle('live', t.status === 'running'); el.innerHTML = `<span class="status-dot"></span><span>${t.status === 'running' ? 'Live' : t.status === 'completed' ? 'Finished' : t.status === 'paused' ? 'Saved' : s.files ? 'Ready' : 'Waiting for data'}</span>`; });
  $$('[data-loss]').forEach(el => el.textContent = t.loss == null ? '—' : t.loss.toFixed(4));
  $$('[data-tokens]').forEach(el => el.textContent = number(t.tokens));
  $$('[data-elapsed]').forEach(el => el.textContent = duration(t.elapsed));
  $$('[data-progress-step]').forEach(el => el.textContent = number(t.step));
  $$('[data-progress-target]').forEach(el => el.textContent = number(c.steps));
  const percent = Math.min(100, Math.round(t.step / c.steps * 100));
  $$('[data-progress-percent]').forEach(el => el.textContent = `${percent}%`);
  $$('[data-progress-fill]').forEach(el => el.style.width = `${percent}%`);
  $$('[data-checkpoint-note]').forEach(el => el.textContent = t.checkpoint_at ? `Last saved at step ${number(t.checkpoint_step)} · Autosaves every ${number(c.checkpoint_every)} steps.` : `Autosaves every ${number(c.checkpoint_every)} steps.`);
  $$('[data-training-hint]').forEach(el => el.textContent = t.status === 'failed' ? t.error || 'Training failed.' : state.execution?.note ? state.execution.note : t.status === 'running' ? 'Training locally. Progress is saved automatically.' : t.status === 'pausing' ? 'Saving your latest checkpoint…' : t.status === 'paused' ? 'Checkpoint saved. Resume whenever you’re ready.' : t.status === 'completed' ? 'Target reached. Export or keep training.' : !s.files ? 'Add data to start training.' : 'Starts from random weights. Nothing is downloaded.');
  const trainButton = $('#train-button');
  if (trainButton) {
    const label = t.status === 'pausing' ? 'Saving checkpoint…' : t.status === 'running' ? 'Pause training' : t.status === 'paused' ? 'Resume training' : t.status === 'completed' ? 'Train more' : t.status === 'failed' ? 'Retry training' : 'Start training';
    trainButton.innerHTML = `${icon(t.status === 'running' || t.status === 'pausing' ? 'pause' : 'play')}<span>${label}</span>`;
    trainButton.disabled = busy || t.status === 'pausing';
  }
  $$('[data-export-button]').forEach(el => el.disabled = !hasModel || running || busy);
  const latest = state.exports.find(e => e.run_id === t.run_id && e.step === t.step);
  $$('[data-export-note]').forEach(el => el.textContent = running ? 'Pause training to export the latest checkpoint.' : latest ? `Latest export: step ${number(latest.step)} · ${bytes(latest.size)}` : hasModel ? 'Text-only GGUF · F32 · Ready to export' : 'Train at least one step to unlock export.');
  $$('[data-export-link]').forEach(el => { el.innerHTML = latest ? `<a class="text-button" style="display:flex;justify-content:center;margin-top:8px" href="/api/exports/${latest.id}/download" download>${icon('download')}Download latest GGUF</a>` : ''; });
  $$('[data-chat-status]').forEach(el => { el.textContent = running ? 'Training' : hasModel ? `Checkpoint ${number(t.step)}` : 'Not trained'; el.className = `badge ${hasModel && !running ? 'lime' : ''}`; });
  const send = $('#send-chat');
  if (send) send.disabled = !hasModel || running || busy;
  const fileSig = JSON.stringify(state.files.map(f => [f.id,f.caption,f.caption_source]));
  if (signatures.files !== fileSig) { signatures.files = fileSig; renderFiles(); }
  const eventSig = state.events.map(e => e.id).join(',');
  if (signatures.events !== eventSig) { signatures.events = eventSig; renderActivity(); }
  const exportSig = state.exports.map(e => e.id).join(',');
  if (signatures.exports !== exportSig) { signatures.exports = exportSig; renderExports(); }
  const chatSig = state.chat.map(m => m.id).join(',');
  if (signatures.chat !== chatSig) { signatures.chat = chatSig; renderChat(); }
  const chartSig = `${t.run_id}:${state.metrics.length}:${t.loss}`;
  if (signatures.chart !== chartSig) { signatures.chart = chartSig; renderChart(); }
}

async function refresh(force = false) {
  const next = await api('/api/state');
  state = next;
  if (force || !$('#view').querySelector('.page-heading')) renderView(); else updateDynamic();
}

function openModal(title, body) {
  const modal = $('#modal');
  $('#modal-content').innerHTML = `<div class="modal-head"><h2>${esc(title)}</h2><button class="icon-button" data-action="close-modal" aria-label="Close">${icon('close')}</button></div><div class="modal-body">${body}</div>`;
  if (!modal.open) modal.showModal();
}

function closeModal() { $('#modal').close(); }

function confirm(title, message, action, label = 'Confirm', danger = false) {
  openModal(title, `<p>${esc(message)}</p><div class="modal-actions"><button class="button secondary" data-action="close-modal">Cancel</button><button class="button ${danger ? 'danger' : 'primary'}" data-action="${action}">${esc(label)}</button></div>`);
}

async function upload(files) {
  if (!files.length) return;
  if (busy) return;
  busy = true; $('#save-status').textContent = 'Saving…';
  const form = new FormData();
  [...files].forEach(file => form.append('files', file));
  try {
    const result = await api('/api/upload', {method:'POST', body:form});
    await refresh(true);
    toast(result.added.length ? `${result.added.length} file${result.added.length === 1 ? '' : 's'} added to your dataset.` : 'Those files are already in your dataset.', result.added.length ? 'success' : 'info');
  } catch (error) { toast(error.message, 'error'); }
  finally { busy = false; $('#save-status').textContent = 'Saved locally'; $('#file-input').value = ''; updateDynamic(); }
}

async function saveConfig(values, notify = true) {
  try {
    state.config = await api('/api/settings', {method:'PATCH', body:JSON.stringify(values)});
    await refresh();
    if (notify) toast('Settings saved locally.');
  } catch (error) { toast(error.message, 'error'); await refresh(); }
}

async function train() {
  if (busy) return;
  const t = state.training;
  if (t.status === 'running') {
    try { await api('/api/training/pause', {method:'POST'}); await refresh(); toast('Pausing and saving your checkpoint…', 'info'); } catch (e) { toast(e.message, 'error'); }
    return;
  }
  if (!state.files.length) { toast('Upload at least one text file or image first.', 'info'); navigate('dataset'); return; }
  busy = true; updateDynamic();
  try {
    if (t.status === 'completed' && t.step >= state.config.steps) await saveConfig({steps:state.config.steps + 1000}, false);
    await api('/api/training/start', {method:'POST'});
    await refresh(); toast(t.step ? 'Training resumed from your checkpoint.' : 'Training started from random weights.');
  } catch (error) { toast(error.message, 'error'); }
  finally { busy = false; updateDynamic(); }
}

async function resetRun() {
  closeModal();
  try { await api('/api/training/reset', {method:'POST'}); await refresh(true); toast('Training reset. Your files and exports were kept.'); } catch (e) { toast(e.message, 'error'); }
}

async function exportModel() {
  if (busy) return;
  busy = true; updateDynamic(); toast('Converting your text model to GGUF…', 'info');
  try {
    const result = await api('/api/export', {method:'POST'});
    await refresh();
    download(result.id);
    toast('GGUF ready. Your download has started.');
  } catch (e) { toast(e.message, 'error'); }
  finally { busy = false; updateDynamic(); }
}

function download(id) {
  const link = document.createElement('a'); link.href = `/api/exports/${id}/download`; link.download = ''; document.body.appendChild(link); link.click(); link.remove();
}

async function fileDetail(id) {
  const file = state.files.find(f => f.id === id);
  if (!file) return;
  if (file.kind === 'image') {
    openModal(file.name, `<img class="modal-image" src="/api/files/${id}/preview?thumbnail=true" alt="${esc(file.name)}"><label class="field-label" for="caption-input">Caption</label><textarea id="caption-input" maxlength="4000" placeholder="Describe what is in this image…">${esc(file.caption)}</textarea><p style="margin-top:8px">${file.caption_source === 'filename' ? 'This caption comes from the filename. Add a descriptive caption for better image training.' : file.caption_source === 'sidecar' ? 'This caption comes from a matching text file. Saving here overrides it.' : file.caption_source === 'ocr' ? 'This caption was extracted locally with Tesseract.' : 'This caption is saved locally.'}</p><div class="modal-actions"><button class="button secondary" data-action="close-modal">Cancel</button><button class="button primary" data-action="save-caption" data-id="${id}">${icon('check')}Save caption</button></div>`);
  } else {
    try { const data = await api(`/api/files/${id}/content`); openModal(file.name, `<div class="text-preview">${esc(data.content)}</div>${data.truncated ? '<p style="margin-top:8px">Preview limited to the first 20 KB. The full file is used for training.</p>' : ''}<div class="modal-actions"><button class="button secondary" data-action="close-modal">Close</button></div>`); } catch (e) { toast(e.message, 'error'); }
  }
}

async function deleteFile(id) {
  const file = state.files.find(f => f.id === id);
  if (!file) return;
  openModal('Remove file?', `<p>Remove <strong>${esc(file.name)}</strong> from your dataset? The file will be deleted from local storage.</p><div class="modal-actions"><button class="button secondary" data-action="close-modal">Cancel</button><button class="button danger" data-action="confirm-delete-file" data-id="${id}">${icon('trash')}Remove file</button></div>`);
}

async function clearFiles() {
  closeModal();
  try { for (const file of [...state.files]) await api(`/api/files/${file.id}`, {method:'DELETE'}); await refresh(true); toast('Dataset cleared.'); } catch (e) { toast(e.message, 'error'); }
}

async function sendChat() {
  const input = $('#chat-prompt');
  const prompt = input.value.trim();
  if (!prompt || busy) return;
  busy = true; updateDynamic();
  const container = $('#chat-messages');
  const loading = document.createElement('div'); loading.className = 'chat-message assistant'; loading.innerHTML = '<small>Your model</small><span class="spinner"></span> Thinking…'; container.appendChild(loading); container.scrollTop = container.scrollHeight;
  try { await api('/api/chat', {method:'POST', body:JSON.stringify({prompt,max_tokens:Math.min(100, state.config.context - 1),temperature:0.8})}); input.value = ''; await refresh(); }
  catch (e) { loading.remove(); toast(e.message, 'error'); }
  finally { busy = false; updateDynamic(); }
}

function help() {
  openModal('Welcome to Forge.', `<p><strong>Your data. Your model.</strong> Forge trains a small language model from random weights on your own files. Nothing pretrained is downloaded.</p><ol><li><strong>Add data.</strong> Upload UTF-8 text and images. Pair an image with a same-named text file or edit its caption.</li><li><strong>Train.</strong> Choose a size and target steps. Progress and checkpoints are saved locally; pause and resume anytime.</li><li><strong>Export.</strong> Convert the trained text decoder to GGUF and open it in llama.cpp, LM Studio, or Ollama.</li></ol><p><strong>Run locally:</strong> <code>./run.sh</code> then open <code>http://localhost:3000</code>. Your data is in <code>workspace/</code>.</p><p><strong>Honest expectations:</strong> Tiny models need lots of data and steps. The GGUF is text-only; the optional visual encoder stays in the checkpoint. Tesseract OCR is used only if installed locally.</p><div class="modal-actions"><a class="button secondary" href="/docs" target="_blank" rel="noopener">${icon('terminal')}API docs</a><button class="button primary" data-action="close-modal">Got it</button></div>`);
}

function projectModal() {
  openModal('Rename your project', `<label class="field-label" for="modal-project-name">Project name</label><input class="text-input" id="modal-project-name" maxlength="80" value="${esc(state.project.name)}"><div class="modal-actions"><button class="button secondary" data-action="close-modal">Cancel</button><button class="button primary" data-action="save-project">${icon('check')}Save project</button></div>`);
}

async function saveProject() {
  const input = $('#modal-project-name') || $('#project-name-input');
  if (!input) return;
  try { state.project = await api('/api/project', {method:'PATCH', body:JSON.stringify({name:input.value})}); closeModal(); updateDynamic(); toast('Project saved.'); } catch (e) { toast(e.message, 'error'); }
}

const actions = {
  browse: () => $('#file-input').click(),
  dataset: () => navigate('dataset'), training: () => navigate('training'), help, project: projectModal,
  menu: () => $('#sidebar').classList.toggle('open'),
  'close-modal': closeModal,
  train, export: exportModel,
  reset: () => confirm('Start a new run?', 'This resets the model and training progress. Your uploaded files and exported GGUFs will be kept.', 'confirm-reset', 'Reset training', true),
  'confirm-reset': resetRun,
  defaults: async () => { if (state.training.step) { toast('Reset training before changing model architecture.', 'info'); return; } await saveConfig({preset:'tiny',context:128,steps:1000,batch_size:'auto',learning_rate:0.001,seed:42,device:'auto',checkpoint_every:100}); },
  'file-detail': el => fileDetail(el.dataset.id),
  'delete-file': el => deleteFile(el.dataset.id),
  'confirm-delete-file': async el => { closeModal(); try { await api(`/api/files/${el.dataset.id}`, {method:'DELETE'}); await refresh(true); toast('File removed.'); } catch (e) { toast(e.message, 'error'); } },
  'clear-files': () => confirm('Clear your dataset?', 'All uploaded files will be removed from local storage. Exported models will be kept.', 'confirm-clear-files', 'Clear dataset', true),
  'confirm-clear-files': clearFiles,
  'save-caption': async el => { try { await api(`/api/files/${el.dataset.id}`, {method:'PATCH', body:JSON.stringify({caption:$('#caption-input').value})}); closeModal(); await refresh(); toast('Caption saved.'); } catch (e) { toast(e.message, 'error'); } },
  'save-project': saveProject,
  'send-chat': sendChat,
  'clear-chat': () => confirm('Clear this conversation?', 'This removes the saved chat history, not your model or training progress.', 'confirm-clear-chat', 'Clear chat', true),
  'confirm-clear-chat': async () => { closeModal(); try { await api('/api/chat', {method:'DELETE'}); await refresh(); toast('Conversation cleared.'); } catch (e) { toast(e.message, 'error'); } },
  download: el => download(el.dataset.id),
  retry: () => location.reload(),
};

document.addEventListener('click', event => {
  const nav = event.target.closest('[data-view]');
  if (nav) { navigate(nav.dataset.view); return; }
  const action = event.target.closest('[data-action]');
  if (action && actions[action.dataset.action]) { event.preventDefault(); actions[action.dataset.action](action); return; }
  const preset = event.target.closest('[data-preset]');
  if (preset && !preset.disabled) { saveConfig({preset:preset.dataset.preset}); return; }
  const filter = event.target.closest('[data-filter]');
  if (filter) { fileFilter = filter.dataset.filter; $$('[data-filter]').forEach(el => el.classList.toggle('active', el.dataset.filter === fileFilter)); renderFiles(); return; }
  const prompt = event.target.closest('[data-prompt]');
  if (prompt) { $('#chat-prompt').value = prompt.dataset.prompt; $('#chat-prompt').focus(); return; }
  const drop = event.target.closest('[data-drop]');
  if (drop && !['running','pausing'].includes(state?.training?.status)) $('#file-input').click();
  if (event.target === $('#modal')) closeModal();
});

document.addEventListener('change', event => {
  if (event.target.id === 'file-input') upload(event.target.files);
  if (event.target.matches('[data-config]')) {
    const key = event.target.dataset.config;
    let value = event.target.value;
    if (['context','steps','seed','checkpoint_every'].includes(key) || (key === 'batch_size' && value !== 'auto')) value = Number(value);
    if (key === 'learning_rate') value = Number(value);
    saveConfig({[key]:value});
  }
});

document.addEventListener('input', event => { if (event.target.id === 'dataset-search') { fileSearch = event.target.value; renderFiles(); } });
document.addEventListener('keydown', event => { if (event.target.matches('[data-drop]') && (event.key === 'Enter' || event.key === ' ')) { event.preventDefault(); $('#file-input').click(); } if (event.target.id === 'chat-prompt' && event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); sendChat(); } });
document.addEventListener('dragover', event => { const drop = event.target.closest('[data-drop]'); if (drop) { event.preventDefault(); drop.classList.add('dragging'); } });
document.addEventListener('dragleave', event => { const drop = event.target.closest('[data-drop]'); if (drop && !drop.contains(event.relatedTarget)) drop.classList.remove('dragging'); });
document.addEventListener('drop', event => { const drop = event.target.closest('[data-drop]'); if (drop) { event.preventDefault(); drop.classList.remove('dragging'); upload(event.dataTransfer.files); } });
window.addEventListener('popstate', () => navigate(location.hash.slice(1) || 'overview', false));
window.addEventListener('hashchange', () => navigate(location.hash.slice(1) || 'overview', false));

function pollDelay() {
  const low = state?.hardware?.tier === 'low';
  return ['running','pausing'].includes(state?.training?.status) ? (low ? 1500 : 1000) : (low ? 3000 : 2000);
}

async function poll() {
  if (document.visibilityState === 'visible') {
    try { await refresh(); if ($('#save-status').textContent === 'Reconnecting…') $('#save-status').textContent = 'Saved locally'; }
    catch { $('#save-status').textContent = 'Reconnecting…'; }
  }
  setTimeout(poll, pollDelay());
}

async function init() {
  try { const saved = localStorage.getItem('forge.view'); view = location.hash.slice(1) || saved || 'overview'; } catch { view = location.hash.slice(1) || 'overview'; }
  if (!validViews.includes(view)) view = 'overview';
  try { await refresh(); navigate(view, false); }
  catch (e) { $('#view').innerHTML = `<div class="empty-page">${icon('info')}<strong>Couldn’t open your workspace.</strong><p>${esc(e.message)} Make sure the local server is running.</p><button class="button primary" data-action="retry">${icon('refresh')}Try again</button></div>`; }
  setTimeout(poll, pollDelay());
}

init();
