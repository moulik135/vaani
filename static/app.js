// VAANI front end: hash router, auth state, recorder with live waveform, and the four workspaces.
// Everything shown comes from the API: language capabilities, prompts, rewards and recordings.
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const reduced = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
const announce = t => { const a = $('#announce'); a.textContent = ''; setTimeout(() => a.textContent = t, 30); };
const show = (el, html, cls = '') => { el.className = 'msg' + (cls ? ' ' + cls : ''); el.innerHTML = html; };
const store = { get: k => { try { return localStorage.getItem('vaani_' + k); } catch { return null; } },
                set: (k, v) => { try { localStorage.setItem('vaani_' + k, v); } catch {} } };

async function api(url, { method = 'GET', json, form } = {}) {
  const opts = { method };
  if (json) { opts.headers = { 'Content-Type': 'application/json' }; opts.body = JSON.stringify(json); }
  if (form) opts.body = form;
  let r;
  try { r = await fetch(url, opts); } catch { throw new Error('Could not reach the VAANI server. Check your connection and try again.'); }
  const j = await r.json().catch(() => ({}));
  if (!r.ok) { const e = new Error(j.error || 'Something went wrong. Please try again.'); e.status = r.status; throw e; }
  return j;
}
function audioForm(blobs, fields = {}) {
  const fd = new FormData();
  [].concat(blobs).forEach((b, i) => fd.append('audio', b, b.name || `speech${i}.wav`));
  for (const [k, v] of Object.entries(fields)) if (v != null) fd.append(k, v);
  return fd;
}

// ---------------------------------------------------------------- recorder
// Browser voice processing reshapes the sound; the models were trained on unprocessed recordings.
const MIC = { audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } };
let activeRecorder = null;

function encodeWav(chunks, rate) {
  const n = chunks.reduce((s, c) => s + c.length, 0);
  const buf = new DataView(new ArrayBuffer(44 + n * 2));
  const str = (o, s) => [...s].forEach((ch, i) => buf.setUint8(o + i, ch.charCodeAt(0)));
  str(0, 'RIFF'); buf.setUint32(4, 36 + n * 2, true); str(8, 'WAVEfmt ');
  buf.setUint32(16, 16, true); buf.setUint16(20, 1, true); buf.setUint16(22, 1, true);
  buf.setUint32(24, rate, true); buf.setUint32(28, rate * 2, true); buf.setUint16(32, 2, true); buf.setUint16(34, 16, true);
  str(36, 'data'); buf.setUint32(40, n * 2, true);
  let o = 44;
  for (const c of chunks) for (const v of c) { buf.setInt16(o, Math.max(-1, Math.min(1, v)) * 0x7fff, true); o += 2; }
  return new Blob([buf], { type: 'audio/wav' });
}

// Mounts a recorder: live waveform from the real microphone, timer, playback, retake.
function recorder(host, { maxSec = 30, onRecorded = () => {}, onCleared = () => {}, canStart = () => null, micTest = true } = {}) {
  host.innerHTML = `<div class="rec">
    <div class="rec__scope"><canvas aria-hidden="true"></canvas></div>
    <div class="rec__bar"><span class="rec__state"><i class="rec__dot"></i><span data-state>Ready to record</span></span>
      <span class="rec__timer" data-timer>0:00 / ${fmt(maxSec)}</span></div>
    <div class="btn-row btn-row--stack"><button class="btn btn--rec" type="button" data-main>Start recording</button>
      ${micTest ? '<button class="btn btn--secondary" type="button" data-test>Test microphone</button>' : ''}</div>
    <audio controls hidden aria-label="Play back your recording"></audio>
    <p class="small muted" data-perm></p></div>`;
  const root = host.firstElementChild, canvas = root.querySelector('canvas'), main = root.querySelector('[data-main]');
  const test = root.querySelector('[data-test]'), stateEl = root.querySelector('[data-state]'), timer = root.querySelector('[data-timer]');
  const audio = root.querySelector('audio'), perm = root.querySelector('[data-perm]');
  let mode = 'idle', live = null, blob = null, url = null, t0 = 0, tick = null;

  const setState = t => stateEl.textContent = t;
  function draw(analyser) {
    const c = canvas.getContext('2d'), dpr = devicePixelRatio || 1;
    canvas.width = canvas.clientWidth * dpr; canvas.height = canvas.clientHeight * dpr;
    const w = canvas.width, h = canvas.height, data = analyser ? new Float32Array(analyser.fftSize) : null;
    const frame = () => {
      c.clearRect(0, 0, w, h);
      c.lineWidth = 2 * dpr; c.lineJoin = 'round';
      c.strokeStyle = mode === 'recording' ? '#4CC7B2' : mode === 'testing' ? '#A99AE8' : '#26354A';
      c.beginPath();
      if (data) {
        analyser.getFloatTimeDomainData(data);
        const step = data.length / w;
        for (let x = 0; x < w; x++) { const y = h / 2 + data[Math.floor(x * step)] * h * 0.9; x ? c.lineTo(x, y) : c.moveTo(x, y); }
      } else { c.moveTo(0, h / 2); c.lineTo(w, h / 2); }
      c.stroke();
      if (data && live) live.raf = requestAnimationFrame(frame);
    };
    frame();
  }
  async function open(capture) {
    const stream = await navigator.mediaDevices.getUserMedia(MIC);
    const ctx = new AudioContext(), src = ctx.createMediaStreamSource(stream), analyser = ctx.createAnalyser();
    analyser.fftSize = 2048; src.connect(analyser);
    live = { stream, ctx, src, chunks: [] };
    if (capture) {
      const proc = ctx.createScriptProcessor(4096, 1, 1);
      proc.onaudioprocess = e => live.chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
      src.connect(proc); proc.connect(ctx.destination); live.proc = proc;
    }
    draw(analyser);
  }
  async function close() {
    if (!live) return null;
    const l = live; live = null;
    cancelAnimationFrame(l.raf); l.proc?.disconnect(); l.src.disconnect(); l.stream.getTracks().forEach(t => t.stop());
    const rate = l.ctx.sampleRate; await l.ctx.close();
    clearInterval(tick);
    return l.chunks.length ? encodeWav(l.chunks, rate) : null;
  }
  async function start() {
    const problem = canStart();
    if (problem) { setState(problem); announce(problem); return; }
    if (activeRecorder && activeRecorder !== api_) await activeRecorder.halt();
    if (mode === 'testing') await stopTest();
    clear();
    try { await open(true); } catch { return failMic(); }
    activeRecorder = api_; mode = 'recording'; root.classList.add('is-recording');
    main.textContent = 'Stop recording'; if (test) test.disabled = true;
    setState('Recording…'); announce('Recording started'); t0 = Date.now();
    tick = setInterval(() => { const s = (Date.now() - t0) / 1000; timer.textContent = `${fmt(s)} / ${fmt(maxSec)}`; if (s >= maxSec) stop(); }, 200);
  }
  async function stop() {
    if (mode !== 'recording') return mode === 'testing' ? stopTest() : undefined;
    mode = 'busy'; blob = await close(); root.classList.remove('is-recording'); if (test) test.disabled = false;
    mode = blob ? 'recorded' : 'idle'; draw(null);
    main.textContent = blob ? 'Retake' : 'Start recording';
    if (!blob) return setState('Nothing was recorded. Please try again.');
    url = URL.createObjectURL(blob); audio.src = url; audio.hidden = false;
    setState('Recorded. Play it back or retake.'); announce('Recording stopped');
    onRecorded(blob);
  }
  function clear() {
    if (url) URL.revokeObjectURL(url);
    const had = !!blob; blob = url = null; audio.hidden = true; audio.removeAttribute('src');
    timer.textContent = `0:00 / ${fmt(maxSec)}`; main.textContent = 'Start recording'; setState('Ready to record');
    if (had) onCleared();
  }
  async function stopTest() { await close(); mode = 'idle'; test.textContent = 'Test microphone'; setState('Ready to record'); draw(null); }
  function failMic() { mode = 'idle'; setState('Microphone access was denied or no microphone was found. Allow it in your browser settings and try again.'); announce('Microphone unavailable'); }

  main.onclick = () => mode === 'recording' ? stop() : mode === 'busy' ? null : start();
  if (test) test.onclick = async () => {
    if (mode === 'testing') return stopTest();
    if (mode === 'recording') return;
    try { await open(false); } catch { return failMic(); }
    if (activeRecorder && activeRecorder !== api_) await activeRecorder.halt();
    activeRecorder = api_; mode = 'testing'; test.textContent = 'Stop test';
    setState('Speak: the line should move with your voice.');
  };
  navigator.permissions?.query({ name: 'microphone' }).then(p => {
    const say = () => perm.textContent = { granted: 'Microphone access allowed.', prompt: 'Your browser will ask for microphone access.',
      denied: "Microphone blocked. Allow it in your browser's site settings." }[p.state] || '';
    say(); p.onchange = say;
  }).catch(() => {});
  requestAnimationFrame(() => draw(null));
  const reset = async () => { if (mode === 'recording' || mode === 'testing') await close(); mode = 'idle';
    root.classList.remove('is-recording'); if (test) { test.disabled = false; test.textContent = 'Test microphone'; } clear(); draw(null); };
  const api_ = { stop, reset, halt: () => (mode === 'recording' || mode === 'testing') && reset() };
  return api_;
}
function fmt(s) { s = Math.floor(s); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`; }

// ---------------------------------------------------------------- state: user + languages
let me = null, LANGS = [], CATS = {};
const langOf = c => LANGS.find(l => l.code === c);
const langName = c => c ? (langOf(c)?.name || c) : 'Not recorded';

function setMe(user) {
  me = user;
  $('#navGuest').hidden = !!me; $('#navUser').hidden = !me;
  $('#vlGuest').hidden = !!me; vlUpdate?.();
}
document.querySelectorAll('[data-logout]').forEach(b => b.onclick = async () => {
  await api('/api/logout', { method: 'POST' }).catch(() => {});
  setMe(null); location.hash = '#/';
});

// ---------------------------------------------------------------- router
const pages = [...document.querySelectorAll('.page')];
const onEnter = { 'app/dashboard': loadDashboard, '': () => heroWave(true) };
let firstRoute = true;
function route() {
  const path = location.hash.replace(/^#\/?/, '');
  let page = pages.find(p => p.dataset.page === path);
  if (!page) { page = pages[0]; }
  if (page.hasAttribute('data-auth') && !me) { sessionStorage.setItem('vaani_next', path); location.replace('#/login'); return; }
  activeRecorder?.halt();  // leaving a page drops a take in progress, keeps finished ones
  pages.forEach(p => p.hidden = p !== page);
  if (page !== pages[0]) heroWave(false);
  $('#wsNav').hidden = !page.dataset.page.startsWith('app/');
  document.title = page.dataset.title;
  document.querySelectorAll('.nav a, .ws-nav a').forEach(a => a.getAttribute('href') === '#/' + page.dataset.page
    ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current'));
  closeMenus();
  onEnter[page.dataset.page]?.();
  if (!firstRoute) { scrollTo(0, 0); page.focus({ preventScroll: true }); }
  firstRoute = false;
}
addEventListener('hashchange', route);
document.querySelector('.skip-link').onclick = e => { e.preventDefault(); pages.find(p => !p.hidden)?.focus(); };

// nav menus
const navEl = $('#nav'), toggle = $('#navToggle'), productBtn = $('#productBtn'), productMenu = $('#productMenu');
function closeMenus() {
  navEl.classList.remove('is-open'); toggle.setAttribute('aria-expanded', 'false'); toggle.setAttribute('aria-label', 'Open menu');
  productMenu.hidden = true; productBtn.setAttribute('aria-expanded', 'false');
}
toggle.onclick = () => { const open = !navEl.classList.contains('is-open'); navEl.classList.toggle('is-open', open);
  toggle.setAttribute('aria-expanded', open); toggle.setAttribute('aria-label', open ? 'Close menu' : 'Open menu'); };
productBtn.onclick = e => { e.stopPropagation(); const open = productMenu.hidden; productMenu.hidden = !open; productBtn.setAttribute('aria-expanded', open); };
document.addEventListener('click', e => { if (!productMenu.hidden && !e.target.closest('.dropdown')) { productMenu.hidden = true; productBtn.setAttribute('aria-expanded', 'false'); } });
document.addEventListener('keydown', e => { if (e.key === 'Escape' && (!productMenu.hidden || navEl.classList.contains('is-open'))) { closeMenus(); productBtn.focus(); } });

// ---------------------------------------------------------------- home: hero sound wave (decorative)
let waveRaf = null;
function heroWave(on) {
  cancelAnimationFrame(waveRaf); waveRaf = null;
  if (!on) return;
  const cv = $('#heroWave'), c = cv.getContext('2d'), dpr = devicePixelRatio || 1;
  const lines = [['#F2B84B', 0.9, 0], ['#4CC7B2', 1.3, 2], ['#A99AE8', 0.7, 4]];
  const frame = t => {
    const w = cv.width = cv.clientWidth * dpr, h = cv.height = cv.clientHeight * dpr;
    c.clearRect(0, 0, w, h); c.lineWidth = 1.6 * dpr;
    lines.forEach(([col, f, ph], i) => {
      c.strokeStyle = col; c.globalAlpha = 0.55 - i * 0.1; c.beginPath();
      for (let x = 0; x <= w; x += 4 * dpr) {
        const k = x / w, env = Math.sin(Math.PI * k) ** 1.5;
        const y = h * 0.55 + Math.sin(k * 10 * f + ph + t / 1400) * h * 0.22 * env * Math.sin(t / 3000 + i);
        x ? c.lineTo(x, y) : c.moveTo(x, y);
      }
      c.stroke();
    });
    if (!reduced()) waveRaf = requestAnimationFrame(frame);
  };
  waveRaf = requestAnimationFrame(frame);
}
document.addEventListener('visibilitychange', () => document.hidden ? cancelAnimationFrame(waveRaf) : !pages[0].hidden && heroWave(true));

// ---------------------------------------------------------------- auth
function fieldError(form, input, msg) {
  form.querySelectorAll('[aria-invalid]').forEach(i => i.removeAttribute('aria-invalid'));
  if (input) { input.setAttribute('aria-invalid', 'true'); input.focus(); }
  show(form.querySelector('.msg'), esc(msg), 'err');
}
async function afterAuth(user) {
  setMe(user);
  const next = sessionStorage.getItem('vaani_next'); sessionStorage.removeItem('vaani_next');
  location.hash = '#/' + (next || 'app/dashboard');
}
$('#loginForm').onsubmit = async e => {
  e.preventDefault();
  const f = e.target, u = $('#lUser'), p = $('#lPass');
  if (!u.value.trim()) return fieldError(f, u, 'Enter your username.');
  if (!p.value) return fieldError(f, p, 'Enter your password.');
  try { const j = await api('/api/login', { method: 'POST', json: { user: u.value.trim(), password: p.value } }); p.value = ''; show(f.querySelector('.msg'), ''); afterAuth(j.user); }
  catch (err) { fieldError(f, null, err.message); }
};
$('#registerForm').onsubmit = async e => {
  e.preventDefault();
  const f = e.target, u = $('#rUser'), p = $('#rPass'), p2 = $('#rPass2');
  if (!/^[A-Za-z0-9_]{3,32}$/.test(u.value.trim())) return fieldError(f, u, 'Username must be 3–32 letters, numbers or underscores.');
  if (p.value.length < 8 || p.value.length > 128) return fieldError(f, p, 'Password must be 8 to 128 characters.');
  if (p.value !== p2.value) return fieldError(f, p2, 'The passwords do not match.');
  if (!$('#rAdult').checked) return fieldError(f, $('#rAdult'), 'VAANI is currently open to adults (18+) only.');
  if (!$('#rPrivacy').checked) return fieldError(f, $('#rPrivacy'), 'Please confirm you have read the privacy summary.');
  try { const j = await api('/api/register', { method: 'POST', json: { user: u.value.trim(), password: p.value } }); p.value = p2.value = ''; show(f.querySelector('.msg'), ''); afterAuth(j.user); }
  catch (err) { fieldError(f, err.message.includes('taken') ? u : null, err.message); }
};

// ---------------------------------------------------------------- dashboard
async function loadDashboard() {
  $('#dName').textContent = me; $('#dId').textContent = me;
  $('#dRecs').innerHTML = '<p class="empty">Loading your recordings…</p>';
  try {
    const [r, c] = await Promise.all([api('/api/rewards'), api('/api/contributions')]);
    const recs = c.contributions;
    $('#dClips').textContent = r.clips; $('#dPoints').textContent = r.points; $('#dCoupons').textContent = r.coupons.length;
    $('#dLangs').textContent = new Set(recs.map(x => x.language).filter(Boolean)).size;
    const into = 50 - r.next_coupon_in;
    $('#dBar').firstElementChild.style.width = (into / 50 * 100) + '%'; $('#dBar').setAttribute('aria-valuenow', into);
    $('#dNextLabel').textContent = `${into} of 50 points. ${r.next_coupon_in} more for your next reward code.`;
    $('#dCouponList').innerHTML = r.coupons.length ? r.coupons.map(k => `<div class="coupon"><span>${esc(k.code)}</span><span class="muted small">${esc(fmtDate(k.created))}</span></div>`).join('')
      : '<p class="empty">No reward codes yet. You earn one every 50 points.</p>';
    const fl = $('#fLang'), fc = $('#fCat');
    fl.innerHTML = '<option value="">All languages</option>' + [...new Set(recs.map(x => x.language || ''))].map(l => `<option value="${esc(l)}">${esc(langName(l))}</option>`).join('');
    fc.innerHTML = '<option value="">All categories</option>' + Object.entries(CATS).map(([k, v]) => `<option value="${k}">${esc(v)}</option>`).join('');
    const render = () => {
      const rows = recs.filter(x => (!fl.value || (x.language || '') === fl.value) && (!fc.value || x.category === fc.value));
      $('#dRecs').innerHTML = !recs.length ? '<p class="empty">No recordings yet. <a href="#/app/voice-lab">Record your first one</a>, which takes about a minute.</p>'
        : !rows.length ? '<p class="empty">No recordings match these filters.</p>'
        : `<div class="table-wrap"><table><caption class="sr-only">Your recordings</caption><thead><tr><th scope="col">Date</th><th scope="col">Language</th><th scope="col">Category</th><th scope="col">Prompt</th><th scope="col">Your transcript</th><th scope="col">Status</th></tr></thead><tbody>
          ${rows.map(x => { const d = x.script === 'Deva' ? ' class="deva"' : '';
            return `<tr><td>${esc(fmtDate(x.created))}</td><td>${esc(langName(x.language))}${x.script ? ` <span class="muted">· ${esc(x.script)}</span>` : ''}</td><td>${esc(CATS[x.category] || '—')}</td><td${d}>${esc(x.prompt || '—')}</td><td${d}>${esc(x.text || '—')}</td><td><span class="pill pill--ok">Received</span></td></tr>`; }).join('')}
          </tbody></table></div>`;
    };
    loadDeva(recs.some(x => x.script === 'Deva'));
    fl.onchange = fc.onchange = render; render();
  } catch (e) { $('#dRecs').innerHTML = `<p class="msg err">${esc(e.message)}</p>`; }
}
function fmtDate(s) { const d = new Date(String(s).replace(' ', 'T') + 'Z'); return isNaN(d) ? s : d.toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' }); }

// Noto Sans Devanagari is loaded only when Devanagari text is shown, never site-wide.
function loadDeva(need = true) {
  if (!need || document.getElementById('devaFont')) return;
  const l = document.createElement('link'); l.id = 'devaFont'; l.rel = 'stylesheet';
  l.href = 'https://fonts.googleapis.com/css2?family=Noto+Sans+Devanagari:wght@400;600;700&display=swap'; document.head.append(l);
}

// ---------------------------------------------------------------- speech recognition
let recBlob = null;
const recMsg = $('#recMsg'), recText = $('#recText'), recEdit = $('#recEditBox');
const recRec = recorder($('#recPanel'), { onRecorded: b => { recBlob = b; recTranscribe(); },
  canStart: () => langOf($('#recLang').value)?.automatic_transcription_enabled ? null : 'Automatic transcription is not available for this language.' });
async function recTranscribe() {
  show(recMsg, 'Transcribing…');
  try {
    const { text } = await api('/api/transcribe', { method: 'POST', form: audioForm(recBlob, { language: $('#recLang').value }) });
    if (!text) return show(recMsg, 'No words were recognised. Try again a little closer to the microphone, or retry.', 'err');
    if (!recText.classList.contains('is-empty')) {
      $('#recHistory').insertAdjacentHTML('afterbegin', `<li>${esc(recEdit.value)}</li>`); $('#recHistoryEmpty').hidden = true;
    }
    recText.textContent = text; recText.classList.remove('is-empty'); recEdit.value = text; $('#recEdit').hidden = false;
    show(recMsg, ''); announce('Transcript ready: ' + text);
  } catch (e) { show(recMsg, esc(e.message), 'err'); }
}
recEdit.oninput = () => recText.textContent = recEdit.value;
$('#recRetry').onclick = () => recBlob && recTranscribe();
$('#recCopy').onclick = async () => {
  try { await navigator.clipboard.writeText(recEdit.value); show(recMsg, 'Copied to clipboard.', 'ok'); }
  catch { recEdit.select(); show(recMsg, 'Press Ctrl+C (or ⌘C) to copy the selected text.'); }
};
$('#recUpload').onclick = () => $('#recFile').click();
$('#recFile').onchange = e => { const f = e.target.files[0]; e.target.value = ''; if (f) { recBlob = f; recTranscribe(); } };
$('#recLang').onchange = () => {
  const l = langOf($('#recLang').value), ok = l?.automatic_transcription_enabled;
  $('#recUnsupported').hidden = ok; $('#recPanel').hidden = !ok; $('#recUpload').hidden = !ok;
  $('#recModel').textContent = ok ? `Experimental · ${l.model_name.split(' + ')[0]}` : 'Not available';
  $('#recModel').className = 'pill ' + (ok ? 'pill--exp' : 'pill--off');
  $('#recNotes').textContent = l?.notes || '';
  if (!ok) recRec.reset();
};

// ---------------------------------------------------------------- speech insights
const insItems = [...document.querySelectorAll('#insSentences li')];
let insTakes = [], insPending = null;
const insRec = recorder($('#insPanel'), {
  onRecorded: b => { insPending = b; $('#insNext').disabled = false; },
  onCleared: () => { insPending = null; $('#insNext').disabled = true; },
  canStart: () => !$('#insAgree').checked ? 'Please tick the box confirming you understand this is experimental.'
    : !langOf($('#insLang').value)?.screening_enabled ? 'Screening is not available for this language.' : null,
});
function insRender() {
  const i = insTakes.length;
  insItems.forEach((li, k) => { li.className = k < i ? 'done' : k === i ? 'current' : '';
    li.querySelector('.done-tag')?.remove(); if (k < i) li.insertAdjacentHTML('beforeend', '<span class="done-tag">Recorded</span>'); });
  $('#insStep').textContent = i < 3 ? `Sentence ${i + 1} of 3` : 'All three recorded';
  $('#insPrompt').textContent = i < 3 ? insItems[i].firstChild.textContent : '';
  $('#insPanel').hidden = i >= 3; $('#insNext').hidden = i >= 3;
}
$('#insNext').onclick = async () => {
  if (!insPending) return;
  insTakes.push(insPending); insPending = null; $('#insNext').disabled = true; await insRec.reset(); insRender();
  if (insTakes.length === 3) insAnalyze(insTakes);
  else announce(`Sentence ${insTakes.length} saved. Next: sentence ${insTakes.length + 1}.`);
};
$('#insUpload').onclick = () => $('#insAgree').checked ? $('#insFile').click() : show($('#insMsg'), 'Please tick the box confirming you understand this is experimental.', 'err');
$('#insFile').onchange = e => { const fs = [...e.target.files].slice(0, 3); e.target.value = ''; if (fs.length) insAnalyze(fs); };
async function insAnalyze(blobs) {
  const out = $('#insResult'); out.innerHTML = '';
  show($('#insMsg'), 'Analysing your samples…');
  try {
    const r = await api('/api/analyze', { method: 'POST', form: audioForm(blobs, { language: $('#insLang').value }) });
    show($('#insMsg'), '');
    out.innerHTML = (r.dysarthric
      ? `<h3>The experimental model detected possible signs associated with dysarthria in these samples.</h3>
         <p>Experimental severity estimate: <strong>${esc(r.severity[0].toUpperCase() + r.severity.slice(1))}</strong>. This estimate was right about half the time in testing.</p>
         <p>Only a qualified professional, such as a speech-language pathologist or neurologist, can assess dysarthria. If you have concerns about your speech, consider speaking to one.</p>`
      : `<h3>No clear indication was detected by this experimental model in the submitted samples.</h3>
         <p>This result does not rule out dysarthria. In testing, the model missed many dysarthric speakers, including all mild cases.</p>`) +
      `<dl class="facts"><div><dt>Recordings analysed</dt><dd>${r.clips}</dd></div><div><dt>Model status</dt><dd>Experimental, not clinically validated</dd></div>
       <div><dt>Date of analysis</dt><dd>${esc(new Date().toLocaleString())}</dd></div></dl>
       <div class="btn-row"><button class="btn btn--secondary" type="button" id="insAgain">Start again</button><a class="btn btn--ghost" href="#/app/practice">Go to Practice Studio</a></div>`;
    $('#insAgain').onclick = () => { insTakes = []; out.innerHTML = ''; insRender(); };
    out.querySelector('h3').setAttribute('tabindex', '-1'); out.querySelector('h3').focus();
  } catch (e) { show($('#insMsg'), esc(e.message), 'err'); insTakes = []; insRender(); }
}
insRender();

// ---------------------------------------------------------------- practice studio
// Easier, shorter targets and more lenient matching on the earlier levels. The user picks the level.
const LEVELS = {
  severe:   { label: 'Short words', words: ['yes', 'no', 'hi', 'bye', 'me', 'go', 'up', 'eat', 'tea', 'home', 'shoe', 'cat'], tolerance: 0.5 },
  moderate: { label: 'Longer words', words: ['water', 'happy', 'window', 'apple', 'doctor', 'pencil', 'yellow', 'music', 'garden', 'morning'], tolerance: 0.34 },
  mild:     { label: 'Phrases & sentences', words: ['butterfly', 'telephone', 'umbrella', 'she sells seashells', 'red lorry yellow lorry',
                      'good morning everyone', 'please pass the salt', 'the sun is shining'], tolerance: 0.2 },
};
const ORDER = ['severe', 'moderate', 'mild'], MILESTONES = [10, 25, 50, 100, 250, 500];
let level = LEVELS[store.get('level')] ? store.get('level') : 'severe', stars = +store.get('stars') || 0, best = +store.get('best') || 0, streak = 0, word = '';
function lev(a, b) { // edit distance
  const d = Array.from({ length: a.length + 1 }, (_, i) => [i, ...Array(b.length).fill(0)]);
  for (let j = 1; j <= b.length; j++) d[0][j] = j;
  for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++)
    d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] !== b[j - 1]));
  return d[a.length][b.length];
}
const norm = s => s.toLowerCase().replace(/[^a-z ]/g, '').replace(/\s+/g, ' ').trim();
function pRender() {
  $('#pStars').textContent = stars; $('#pStreak').textContent = streak; $('#pBest').textContent = best; $('#pWord').textContent = word;
  const next = MILESTONES.find(m => m > stars);
  $('#pMilestone').textContent = next ? `Next milestone: ${next} stars.` : 'Every milestone reached. Wonderful work.';
  $('#pLevels').innerHTML = ORDER.map(k => `<button type="button" data-l="${k}" aria-pressed="${k === level}">${LEVELS[k].label}</button>`).join('');
  $('#pLevels').querySelectorAll('button').forEach(b => b.onclick = () => setLevel(b.dataset.l));
}
function setLevel(l) { level = l; store.set('level', l); streak = 0; nextWord(); }
function nextWord() { const w = LEVELS[level].words.filter(x => x !== word); word = w[Math.floor(Math.random() * w.length)]; pRec?.reset(); pRender(); }
const pRec = recorder($('#pPanel'), { maxSec: 10, micTest: false, onRecorded: async blob => {
  const msg = $('#pMsg'); show(msg, 'Listening…');
  try {
    const { text } = await api('/api/transcribe', { method: 'POST', form: audioForm(blob, { language: 'en-IN' }) }), heard = norm(text);
    if (heard && lev(heard, norm(word)) / Math.max(word.length, 1) <= LEVELS[level].tolerance) {
      const before = stars; stars += 1 + ORDER.indexOf(level); streak++; best = Math.max(best, streak);
      store.set('stars', stars); store.set('best', best);
      const hit = MILESTONES.find(m => before < m && stars >= m);
      show(msg, `Well done. That matched “${esc(word)}”.${hit ? ` You reached ${hit} stars!` : ''}`, 'ok');
      if (streak >= 5 && level !== 'mild') { const up = ORDER[ORDER.indexOf(level) + 1]; setLevel(up);
        return show(msg, `Five in a row! Moving to ${LEVELS[up].label}. You can switch back at any time.`, 'ok'); }
      setTimeout(nextWord, 900); pRender();
    } else {
      streak = 0; pRender();
      show(msg, heard ? `The recogniser heard “${esc(text)}”. Recognition often struggles with atypical speech, so this is not a judgement of you. Try again, or choose Next one.`
        : 'The recogniser did not pick up any words. Try again whenever you are ready.');
    }
  } catch (e) { show(msg, esc(e.message), 'err'); }
} });
$('#pSkip').onclick = () => { show($('#pMsg'), ''); nextWord(); };
nextWord();

// ---------------------------------------------------------------- voice lab
let vl = { prompts: [], open: false, i: 0, blob: null, auto: null };
const HI = { 'Language name (required)': 'भाषा का नाम (ज़रूरी)', 'Regional dialect (optional)': 'क्षेत्रीय बोली (वैकल्पिक)', 'Your prompt': 'आपका वाक्य', 'Read this aloud': 'इसे ज़ोर से पढ़ें' };
const setText = (el, en) => { el.dataset.en = en; el.dataset.hi = HI[en]; el.textContent = el.closest('[lang="hi"]') ? HI[en] : en; };
const vlLang = $('#vlLang'), vlScript = $('#vlScript'), vlCat = $('#vlCat'), vlText = $('#vlText'), vlMsg = $('#vlMsg');
const vlRec = recorder($('#vlPanel'), {
  onRecorded: b => { vl.blob = b; vl.auto = null; vlUpdate(); },
  onCleared: () => { vl.blob = null; vl.auto = null; vlUpdate(); },
});
function vlUpdate() {
  const l = langOf(vlLang.value);
  $('#vlSubmit').disabled = !(vl.blob && me);
  $('#vlAuto').hidden = !(vl.blob && l?.automatic_transcription_enabled);
}
function vlLangChanged() {
  const l = langOf(vlLang.value);
  vlScript.innerHTML = l.scripts.map(s => `<option value="${s.code}">${esc(s.name)}</option>`).join('');
  setText($('#vlDialectLabel'), l.code === 'und' ? 'Language name (required)' : 'Regional dialect (optional)');
  const cap = (on, yes, no) => `<span class="pill ${on ? (on === 'exp' ? 'pill--exp' : 'pill--ok') : 'pill--off'}">${on ? yes : no}</span>`;
  $('#vlCaps').innerHTML = cap(true, 'Collection', '') + cap(true, 'Manual transcript', '') +
    cap(l.automatic_transcription_enabled && 'exp', 'Auto transcript: experimental', 'Auto transcript: not available') +
    cap(l.screening_enabled && 'exp', 'Screening: experimental', 'Screening: not available');
  vlPrompts();
}
async function vlPrompts() {
  const deva = vlScript.value === 'Deva'; loadDeva(deva);
  const base = vlLang.value === 'und' ? '' : vlLang.value.split('-')[0];
  try {
    const r = await api(`/api/prompts?language=${encodeURIComponent(vlLang.value)}&script=${vlScript.value}&category=${vlCat.value}`);
    vl.prompts = r.prompts; vl.open = r.open; vl.i = Math.floor(Math.random() * r.prompts.length);
  } catch (e) { vl.prompts = ['']; show(vlMsg, esc(e.message), 'err'); }
  const p = $('#vlPrompt');
  p.classList.toggle('deva', deva && !vl.open); p.classList.toggle('is-open', vl.open);
  p.lang = vl.open ? 'en' : (base || '');
  vlText.classList.toggle('deva', deva); vlText.lang = base || '';
  setText($('#vlPromptLabel'), vl.open ? 'Your prompt' : 'Read this aloud');
  $('#vlSame').hidden = vl.open; $('#vlNewPrompt').hidden = vl.prompts.length < 2;
  p.textContent = vl.prompts[vl.i];
}
// the About you answers are remembered on this device, so they need filling in only once
const ABOUT = ['vlEmail', 'vlGender', 'vlAge', 'vlSeverity'];
ABOUT.forEach(id => { const v = store.get(id); if (v != null) $('#' + id).value = v; });
vlLang.onchange = vlLangChanged; vlScript.onchange = vlCat.onchange = vlPrompts;
$('#vlNewPrompt').onclick = () => { vl.i = (vl.i + 1) % vl.prompts.length; $('#vlPrompt').textContent = vl.prompts[vl.i]; };
$('#vlSame').onclick = () => { vlText.value = vl.prompts[vl.i]; vlText.focus(); };
$('#vlAuto').onclick = async () => {
  show(vlMsg, 'Transcribing…');
  try {
    const { text } = await api('/api/transcribe', { method: 'POST', form: audioForm(vl.blob, { language: vlLang.value }) });
    if (!text) return show(vlMsg, 'No words were recognised. Please type what you said.', 'err');
    vl.auto = text; vlText.value = text; vlText.focus();
    show(vlMsg, 'Suggested transcript added. Please correct it so it matches what you said.', 'ok');
  } catch (e) { show(vlMsg, esc(e.message), 'err'); }
};
$('#vlSubmit').onclick = async () => {
  const fail = (el, m) => { show(vlMsg, esc(m), 'err'); el.setAttribute('aria-invalid', 'true'); el.focus(); };
  document.querySelectorAll('[data-page="app/voice-lab"] [aria-invalid]').forEach(i => i.removeAttribute('aria-invalid'));
  if (!me) return show(vlMsg, 'Please <a href="#/login">log in</a> to submit.', 'err');
  if (vlLang.value === 'und' && !$('#vlDialect').value.trim()) return fail($('#vlDialect'), 'Please name the language you recorded in.');
  const email = $('#vlEmail').value.trim();
  if (email && !/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(email)) return fail($('#vlEmail'), "That email address doesn't look right. Leave it empty if you prefer.");
  if (!$('#vlGender').value) return fail($('#vlGender'), 'Please choose a gender option (or "Prefer not to say").');
  if (!$('#vlAge').value) return fail($('#vlAge'), 'Please choose your age group.');
  if (!vlText.value.trim()) return fail(vlText, 'Please type what you actually said.');
  if (!$('#vlConsent').checked) return fail($('#vlConsent'), 'Consent to store the recording for research is required to contribute.');
  const btn = $('#vlSubmit'); btn.disabled = true; show(vlMsg, 'Uploading…');
  try {
    const r = await api('/api/contribute', { method: 'POST', form: audioForm(vl.blob, {
      prompt: vl.prompts[vl.i], text: vlText.value.trim(), consent: 'yes', consent_training: $('#vlTrain').checked ? 'yes' : 'no',
      language: vlLang.value, script: vlScript.value, dialect: $('#vlDialect').value.trim(), category: vlCat.value, auto_text: vl.auto,
      email, gender: $('#vlGender').value, age_group: $('#vlAge').value, self_severity: $('#vlSeverity').value }) });
    ABOUT.forEach(id => store.set(id, $('#' + id).value));
    show(vlMsg, `Thank you. 10 points added, ${r.points} in total.` + (r.new_coupon
      ? ` <br>You earned a reward code: <b>${esc(r.new_coupon.code)}</b>. Redemption availability depends on future partner integration.` : ''), 'ok');
    announce('Recording submitted. Thank you.');
    vlText.value = ''; await vlRec.reset(); $('#vlNewPrompt').click();
  } catch (e) { show(vlMsg, esc(e.message), 'err'); if (e.status === 401) setMe(null); }
  vlUpdate();
};

// ---------------------------------------------------------------- theme
// The head script already applied the saved or system theme; this only syncs the button and saves explicit choices.
const themeBtn = $('#themeToggle');
function applyTheme(t) {
  const light = t === 'light';
  document.documentElement.dataset.theme = t;
  themeBtn.textContent = light ? '☾' : '☀';
  themeBtn.setAttribute('aria-label', light ? 'Switch to dark mode' : 'Switch to light mode');
  document.querySelector('meta[name="theme-color"]').content = light ? '#F7F5EF' : '#0B1220';
}
applyTheme(document.documentElement.dataset.theme || 'dark');
themeBtn.onclick = () => { const t = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light'; applyTheme(t); store.set('theme', t); };

// ---------------------------------------------------------------- page language (Contribute, Voice Lab)
// shortcut: Hindi strings live in data-hi attributes (our own markup, so innerHTML is safe); move to a translation table if many more pages get Hindi.
const uiPages = [...document.querySelectorAll('.lang-switch select')].map(sel => sel.closest('.page'));
function setUiLang(l) {
  uiPages.forEach(page => {
    page.querySelectorAll('[data-hi]').forEach(el => { el.dataset.en ??= el.innerHTML; el.innerHTML = l === 'hi' ? el.dataset.hi : el.dataset.en; });
    page.lang = l; page.querySelector('.lang-switch select').value = l;
  });
  loadDeva(l === 'hi');
}
uiPages.forEach(page => page.querySelector('.lang-switch select').onchange = e => { setUiLang(e.target.value); store.set('ui_lang', e.target.value); });
if (store.get('ui_lang') === 'hi') setUiLang('hi');

// ---------------------------------------------------------------- boot
(async () => {
  try {
    const j = await api('/api/languages'); LANGS = j.languages; CATS = j.categories;
    $('#homeLangCount').textContent = LANGS.length;
    const opts = filter => LANGS.map(l => `<option value="${l.code}"${filter(l) ? '' : ' disabled'}>${esc(l.name)}${filter(l) ? '' : ' (not available yet)'}</option>`).join('');
    $('#recLang').innerHTML = LANGS.map(l => `<option value="${l.code}">${esc(l.name)}${l.automatic_transcription_enabled ? '' : ' (manual only)'}</option>`).join('');
    $('#insLang').innerHTML = opts(l => l.screening_enabled);
    vlLang.innerHTML = LANGS.filter(l => l.collection_enabled).map(l => `<option value="${l.code}">${esc(l.name)}</option>`).join('');
    vlCat.innerHTML = Object.entries(CATS).map(([k, v]) => `<option value="${k}">${esc(v)}</option>`).join('');
    $('#recLang').onchange(); vlLangChanged();
  } catch (e) { document.querySelectorAll('#recMsg, #vlMsg, #insMsg').forEach(m => show(m, esc(e.message), 'err')); }
  try { setMe((await api('/api/me')).user); } catch { setMe(null); }
  route();
})();
