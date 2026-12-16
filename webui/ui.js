'use strict';
const $ = id => document.getElementById(id);
const paths = {
  snow: 'M12 2v20M3.34 7l17.32 10M3.34 17 20.66 7M9 4l3 3 3-3M9 20l3-3 3 3M4 10l3.9-.4L6.5 6M17.5 18l-1.4-3.6L20 14M4 14l3.9.4L6.5 18M17.5 6l-1.4 3.6L20 10',
  panel: 'M5 4h14q2 0 2 2v12q0 2-2 2H5q-2 0-2-2V6q0-2 2-2ZM9 4v16', plus:'M5 12h14M12 5v14',
  settings:'M10 2h4l.7 2.6 2 .9 2.4-1.2 2 3.5-2 1.9v4.6l2 1.9-2 3.5-2.4-1.2-2 .9L14 22h-4l-.7-2.6-2-.9-2.4 1.2-2-3.5 2-1.9V9.7l-2-1.9 2-3.5 2.4 1.2 2-.9ZM15.5 12a3.5 3.5 0 1 0-7 0 3.5 3.5 0 1 0 7 0',
  sliders:'M3 7h3m5 0h10M3 17h10m5 0h3M11 7a2.5 2.5 0 1 0-5 0 2.5 2.5 0 1 0 5 0M18 17a2.5 2.5 0 1 0-5 0 2.5 2.5 0 1 0 5 0',
  bulb:'M9 17c0-4-4-4-4-9a7 7 0 0 1 14 0c0 5-4 5-4 9ZM10 21h4',
  pen:'M4 16 17 3q1-1 2 0l2 2q1 1 0 2L8 20l-5 1ZM15 5l4 4',
  book:'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5Q17 3 12 6v14',code:'M7 7l-5 5 5 5M17 7l5 5-5 5M14 4l-4 16',
  arrow:'M12 20V4m-7 7 7-7 7 7',stop:'M6 6h12v12H6Z',close:'M6 6l12 12M6 18 18 6',
  chat:'M3 6q0-2 2-2h14q2 0 2 2v10q0 2-2 2H9l-6 3Z',trash:'M3 6h18M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7',
  copy:'M9 9h12v12H9ZM5 15H3V3h12v2',retry:'M4 10a8 8 0 1 1 1 7M4 4v6h6'
};
function icon(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg','svg');
  svg.setAttribute('viewBox','0 0 24 24');
  svg.setAttribute('aria-hidden','true');
  const path = document.createElementNS(svg.namespaceURI,'path');
  path.setAttribute('d',paths[name]);
  if (name === 'stop') path.setAttribute('fill','currentColor');
  svg.append(path);
  return svg;
}
document.querySelectorAll('[data-icon]').forEach(el => el.replaceWith(icon(el.dataset.icon)));
function el(tag, text = '', cls = '') {
  const node = document.createElement(tag);
  node.className = cls;
  node.textContent = text;
  return node;
}
function button(name, label, action) {
  const b = el('button');
  b.title = label;
  b.setAttribute('aria-label',label);
  b.append(icon(name));
  b.onclick = action;
  return b;
}
let timer;
function notice(message) {
  $('notice').textContent = message;
  $('notice').hidden = false;
  clearTimeout(timer);
  timer = setTimeout(() => $('notice').hidden = true, 4200);
}
function read(key, fallback) {
  try { return JSON.parse(localStorage.getItem('yuki.' + key)) ?? fallback; }
  catch { return fallback; }
}
function store(key, value) {
  try { localStorage.setItem('yuki.' + key, JSON.stringify(value)); }
  catch { notice('Could not save locally. Check available storage.'); }
}
const defaults = {temperature:0.8, top_k:50, top_p:0.95, max_tokens:1024};
const presets = {Balanced:[0.8,50,0.95],Creative:[1.1,80,0.98],Focused:[0.3,20,0.8],Greedy:[0,0,1]};
const settings = {...defaults, showStats:true, ...read('settings',{})};
let systemPrompt = '';
const fields = Object.keys(defaults);
function syncSettings() {
  fields.forEach(key => $(key).value = $(key+'Value').value = settings[key]);
  for (const b of $('presets').children) {
    b.setAttribute('aria-pressed', presets[b.textContent].every((v,i) => settings[fields[i]] === v));
  }
  $('prompt').value = settings.system_prompt ?? systemPrompt;
  $('showStats').checked = settings.showStats;
  store('settings',settings);
}
for (const [name, values] of Object.entries(presets)) {
  const b = el('button',name);
  b.onclick = () => {
    values.forEach((v,i) => settings[fields[i]] = v);
    syncSettings();
  };
  $('presets').append(b);
}
for (const [key,label,min,max,step] of [
  ['temperature','Temperature',0,2,.01],['top_k','Top-K',0,200,1],
  ['top_p','Top-P',.05,1,.01],['max_tokens','Max tokens',1,4096,1]
]) {
  const wrap = el('div','','range'), caption = el('label',label);
  const slider = el('input'), value = el('input');
  Object.assign(slider,{type:'range',id:key,min,max,step});
  Object.assign(value,{type:'number',id:key+'Value',min,max,step});
  slider.setAttribute('aria-label',label);
  caption.append(value);
  wrap.append(caption,slider);
  $('ranges').append(wrap);
  slider.oninput = () => {
    settings[key] = slider.valueAsNumber;
    syncSettings();
  };
  value.onchange = () => {
    slider.value = value.value || settings[key];
    slider.oninput();
  };
}
$('prompt').oninput = () => { settings.system_prompt = $('prompt').value; store('settings',settings); };
$('showStats').onchange = () => { settings.showStats = $('showStats').checked; store('settings',settings); updateStats(); };
$('reset').onclick = () => {
  Object.assign(settings,defaults,{showStats:true});
  delete settings.system_prompt;
  syncSettings();
  updateStats();
};
syncSettings();
document.querySelectorAll('[data-settings]').forEach(b => b.onclick = () => {
  document.body.classList.remove('opened');
  $('settings').showModal();
});
$('close').onclick = $('done').onclick = () => $('settings').close();
const mobile = matchMedia('(max-width:800px)');
$('collapse').onclick = $('shade').onclick = () => {
  document.body.classList.remove('opened');
  if (!mobile.matches) document.body.classList.add('collapsed');
};
$('expand').onclick = () => {
  document.body.classList.remove('collapsed');
  if (mobile.matches) document.body.classList.add('opened');
};
let ready = false, running = null, statusTimer;
const sizes = n => {
  const i = Math.min(3, Math.floor(Math.log(Math.max(n,1))/Math.log(1000)));
  return (n/1000**i).toFixed(i ? 1 : 0) + ' ' + ['B','KB','MB','GB'][i];
};
function refreshInput() {
  $('send').disabled = !running && (!ready || !$('input').value.trim());
  $('input').style.height = 'auto';
  $('input').style.height = $('input').scrollHeight + 'px';
}
async function poll() {
  clearTimeout(statusTimer);
  let data;
  try {
    const response = await fetch('/api/status',{cache:'no-store',signal:AbortSignal.timeout(10000)});
    if (!response.ok) throw Error();
    data = await response.json();
  } catch { data = {state:'error',error:'Cannot reach the local server.',offline:true}; }
  const {state,model,hardware,downloaded=0,total=0} = data;
  ready = state === 'ready';
  document.body.dataset.state = state;
  systemPrompt = data.system_prompt ?? systemPrompt;
  if (settings.system_prompt == null && document.activeElement !== $('prompt')) $('prompt').value = systemPrompt;
  $('model').textContent = model || 'Local model';
  $('hardware').textContent = hardware || 'Local runtime';
  $('model').title = $('model').textContent;
  $('hardware').title = $('hardware').textContent;
  const label = {ready:'Ready',loading:'Loading model',downloading:'Downloading model',verifying:'Verifying model',error:'Unavailable'}[state] || 'Connecting';
  $('state').textContent = label;
  $('progress').hidden = ready;
  $('phase').textContent = data.error || label;
  $('retry').hidden = state !== 'error';
  const bar = $('progress').querySelector('progress');
  bar.hidden = state === 'error';
  bar.removeAttribute('value');
  $('bytes').textContent = '';
  if (state === 'downloading') {
    $('bytes').textContent = sizes(downloaded);
    if (total > 0) {
      bar.max = total;
      bar.value = downloaded;
      $('bytes').textContent += ` / ${sizes(total)} · ${Math.floor(bar.position*100)}%`;
    }
  }
  refreshInput();
  if (!ready && (state !== 'error' || data.offline)) statusTimer = setTimeout(poll,data.offline ? 3000 : 700);
}
$('retry').onclick = async () => {
  clearTimeout(statusTimer);
  $('retry').disabled = true;
  try {
    const response = await fetch('/api/retry',{method:'POST'});
    if (!response.ok) throw Error();
  } catch { notice('Could not restart the model.'); }
  $('retry').disabled = false;
  poll();
};
const chats = read('chats',[]);
let chat = chats.find(c => c.id === read('active',null)) || {messages:[]};
const title = c => c.messages[0]?.content.slice(0,65) || 'New chat';
function historyList() {
  $('history').replaceChildren();
  $('title').textContent = title(chat);
  if (!chats.length) $('history').append(el('small','No conversations yet'));
  for (const item of chats) {
    const row = el('div','',item === chat ? 'row current' : 'row');
    const select = button('chat',title(item),() => openChat(item));
    select.append(el('span',title(item)));
    row.append(select,button('trash','Delete chat',() => {
      $('confirm').showModal();
      $('remove').onclick = () => {
        $('confirm').close();
        chats.splice(chats.indexOf(item),1);
        if (item === chat) openChat({messages:[]});
        store('chats',chats);
        historyList();
      };
    }));
    $('history').append(row);
  }
}
$('cancel').onclick = () => $('confirm').close();
function openChat(item) {
  document.body.classList.remove('opened');
  if (item !== chat) stop();
  chat = item;
  store('active',chat.id || null);
  $('input').value = '';
  refreshInput();
  historyList();
  render();
  if (!mobile.matches) $('input').focus();
}
$('new').onclick = $('mobileNew').onclick = () => openChat({messages:[]});
function copyButton(text, code = false) {
  const copy = button('copy',code ? 'Copy Code' : 'Copy response',async () => {
    try {
      if (navigator.clipboard) await navigator.clipboard.writeText(text);
      else {
        const field = document.createElement('textarea');
        field.value = text;
        document.body.append(field);
        field.select();
        const ok = document.execCommand('copy');
        field.remove();
        if (!ok) throw Error('Clipboard unavailable');
      }
      notice('Copied to clipboard');
    } catch { notice('Clipboard unavailable. Select the text to copy it.'); }
  });
  if (code) copy.append('Copy Code');
  return copy;
}
function markdown(node,text) {
  if (!window.marked || !window.DOMPurify) {
    node.style.whiteSpace = 'pre-wrap';
    node.textContent = text;
    return;
  }
  const fragment = DOMPurify.sanitize(marked.parse(text,{breaks:true}),{
    RETURN_DOM_FRAGMENT:true,
    ALLOWED_TAGS:'p br h1 h2 h3 h4 h5 h6 ul ol li strong em del blockquote hr pre code a table thead tbody tr th td'.split(' '),
    ALLOWED_ATTR:['href','class','start'],ALLOW_DATA_ATTR:false
  });
  for (const n of fragment.querySelectorAll('[class]')) {
    if (n.tagName !== 'CODE' || !/^language-[\w+#.-]+$/.test(n.className)) n.removeAttribute('class');
  }
  fragment.querySelectorAll('a').forEach(a => {
    if (!/^https?:\/\//i.test(a.getAttribute('href') || '')) a.removeAttribute('href');
    a.target = '_blank'; a.rel = 'noopener noreferrer';
  });
  for (const code of fragment.querySelectorAll('pre > code')) {
    const lang = code.className.slice(9);
    const bar = el('div',lang || 'code','codebar');
    bar.append(copyButton(code.textContent,true));
    code.before(bar);
    if (window.hljs && hljs.getLanguage(lang)) hljs.highlightElement(code);
  }
  node.replaceChildren(fragment);
}
const scroll = $('scroll');
const nearEnd = () => scroll.scrollHeight - scroll.clientHeight - scroll.scrollTop < 65;
function bottom() { scroll.scrollTop = scroll.scrollHeight; $('jump').hidden = true; }
$('jump').onclick = bottom;
scroll.onscroll = () => $('jump').hidden = nearEnd() || !chat.messages.length;
function stats(message) {
  return [message?.tokens != null && `${message.tokens} tokens`,message?.tok_s != null && `${Number(message.tok_s).toFixed(1)} tok/s`,message?.status].filter(Boolean).join(' · ');
}
function updateStats() {
  const latest = chat.messages.at(-1);
  $('stats').textContent = settings.showStats ? stats(latest) : '';
  $('speed').textContent = settings.showStats && latest?.tok_s != null ? ` / ${latest.tok_s} tok/s` : '';
  $('keys').hidden = Boolean($('stats').textContent);
  document.querySelectorAll('.metrics').forEach(n => n.hidden = !settings.showStats);
}
function render() {
  $('welcome').hidden = !!chat.messages.length;
  $('messages').replaceChildren();
  chat.messages.forEach((message,i) => {
    const article = el('article','',message.role);
    $('messages').append(article);
    if (running && i >= chat.messages.length - 2) article.classList.add('arrive');
    if (message.role === 'user') { article.textContent = message.content; return; }
    const author = el('div','Yuki','author');
    author.prepend(icon('snow'));
    const content = el('div','','content');
    article.append(author,content);
    if (running?.message === message) {
      running.node = content;
      running.shown = message.content.length;
      content.style.whiteSpace = 'pre-wrap';
      content.textContent = message.content;
      content.classList.toggle('pending',!message.content);
      return;
    }
    markdown(content,message.content);
    const tools = el('div','','tools');
    if (message.content) tools.append(copyButton(message.content));
    if (i === chat.messages.length-1) tools.append(button('retry','Regenerate response',() => generate()));
    tools.append(el('span',stats(message),'metrics'));
    article.append(tools);
  });
  updateStats();
  bottom();
}
function finish(run,status) {
  if (run !== running) return;
  const follow = nearEnd();
  running = null;
  run.message.status = status;
  store('chats',chats);
  $('send').replaceChildren(icon('arrow'));
  $('send').title = 'Send message';
  $('send').setAttribute('aria-label','Send message');
  refreshInput();
  const pos = scroll.scrollTop;
  render();
  if (!follow) scroll.scrollTop = pos;
}
function stop() {
  if (!running) return;
  running.controller.abort();
  finish(running,'Stopped');
}
async function* events(body) {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';
  try {
    while (true) {
      const {value,done} = await reader.read();
      buffer += value || '';
      const lines = buffer.split(/\r?\n/);
      buffer = done ? '' : lines.pop();
      for (const line of lines) if (line.startsWith('data:') && line.slice(5).trim()) yield JSON.parse(line.slice(5));
      if (done) break;
    }
  } finally { reader.cancel().catch(() => {}); }
}
async function generate(text) {
  if (!ready || running) return;
  if (text) {
    if (chat.id) chats.splice(chats.indexOf(chat),1);
    else chat.id = crypto.randomUUID?.() ?? `${Date.now()}-${Math.random()}`;
    chats.unshift(chat);
    chat.messages.push({role:'user',content:text});
    $('input').value = '';
  } else chat.messages.pop();
  store('active',chat.id);
  store('chats',chats);
  const messages = chat.messages.filter(m => m.content).map(({role,content}) => ({role,content}));
  const message = {role:'assistant',content:''};
  chat.messages.push(message);
  const run = running = {controller:new AbortController(),message};
  $('send').replaceChildren(icon('stop'));
  $('send').title = 'Stop generating';
  $('send').setAttribute('aria-label','Stop generating');
  refreshInput(); historyList(); render();
  try {
    const {showStats,...params} = settings;
    const response = await fetch('/api/chat',{
      method:'POST',signal:run.controller.signal,headers:{'Content-Type':'application/json'},
      body:JSON.stringify({messages,system_prompt:systemPrompt,...params})
    });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw Error(error.message || error.detail || `Request failed (${response.status})`);
    }
    for await (const evt of events(response.body)) {
      if (running !== run) return;
      if (evt.type === 'error') throw Error(evt.message);
      if (evt.type === 'done') {
        message.tokens = evt.tokens;
        message.tok_s = evt.tok_s;
        finish(run,message.content ? '' : 'Empty response');
        return;
      }
      if (evt.type !== 'token') continue;
      message.content += evt.text;
      message.tok_s = evt.tok_s;
      if (!run.frame) run.frame = requestAnimationFrame(() => {
        run.frame = null;
        if (running !== run) return;
        const follow = nearEnd();
        run.node.classList.remove('pending');
        const fresh = document.createElement('span');
        fresh.textContent = message.content.slice(run.shown || 0);
        run.shown = message.content.length;
        fresh.className = 'incoming';
        run.node.append(fresh);
        updateStats();
        if (follow) bottom();
      });
    }
    throw Error('The response ended unexpectedly.');
  } catch (error) {
    if (running !== run) return;
    finish(run,'Interrupted');
    notice(error.message);
    poll();
  }
}
$('composer').onsubmit = e => {
  e.preventDefault();
  if (running) stop();
  else if ($('input').value.trim()) generate($('input').value.trim());
};
$('input').oninput = refreshInput;
$('input').onkeydown = e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!running) $('composer').requestSubmit();
  }
};
document.onkeydown = e => {
  if (e.key !== 'Escape' || document.querySelector('dialog[open]')) return;
  if (document.body.classList.contains('opened')) document.body.classList.remove('opened');
  else stop();
};
document.querySelectorAll('[data-prompt]').forEach(b => b.onclick = () => {
  document.body.classList.remove('opened');
  $('input').value = b.dataset.prompt.replace('\\n','\n');
  refreshInput(); $('input').focus();
});
historyList(); render(); poll();

// Layered, slowly folding ribbons clipped to a luminous glass sphere.
const canvas = $('orb');
canvas.width = canvas.height = 520;
const ctx = canvas.getContext('2d');
ctx.setTransform(2,0,0,2,260,260);
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
function gradient(g,stops) {
  for (const [at,color] of stops) g.addColorStop(at,color);
  return g;
}
const aura = gradient(ctx.createRadialGradient(0,0,60,0,0,129),[[0,'#8879ff66'],[1,'#6755ff00']]);
const glass = gradient(ctx.createRadialGradient(-36,-46,0,0,0,82),[[0,'#94dfff'],[.4,'#666be2'],[.8,'#382871'],[.97,'#866df4'],[1,'#d3cfff']]);
const rim = gradient(ctx.createRadialGradient(0,0,45,0,0,82),[[0,'#110c5100'],[.85,'#9d8aff38'],[1,'#e3efffcc']]);
function draw(time) {
  ctx.clearRect(-130,-130,260,260);
  ctx.save();
  ctx.fillStyle = aura; ctx.fillRect(-130,-130,260,260);
  ctx.beginPath(); ctx.arc(0,0,82,0,Math.PI*2); ctx.clip();
  ctx.fillStyle = glass; ctx.fillRect(-82,-82,164,164);
  ctx.rotate(-.45 + .18*Math.sin(time*.6));
  ctx.globalCompositeOperation = 'screen';
  for (let layer=0;layer<3;layer++) {
    const t = time + layer*2.09;
    ctx.strokeStyle = ['#66ddff','#ad82ff','#f79cff'][layer];
    for (let j=0;j<41;j++) {
      const f = j/40, y = f*65-38+14*Math.sin(t);
      ctx.globalAlpha = .07+.25*f**5;
      ctx.lineWidth = .75;
      ctx.beginPath(); ctx.moveTo(-98,y-34*Math.cos(t));
      ctx.bezierCurveTo(-40+42*Math.sin(t),y+105*Math.cos(t+f),25,y-125*Math.sin(t+f*1.7),98,y+34*Math.sin(t));
      ctx.stroke();
    }
    ctx.rotate(.63);
  }
  ctx.globalAlpha = 1; ctx.fillStyle = rim; ctx.fillRect(-85,-85,170,170);
  ctx.restore();
}
let frame, last = 0;
function animate(now) {
  if (now-last > 32 || reduced.matches) { draw(now*.00065); last = now; }
  if (!reduced.matches) frame = requestAnimationFrame(animate);
}
function toggleOrb() {
  cancelAnimationFrame(frame);
  if (!$('welcome').hidden) animate(performance.now());
}
new MutationObserver(toggleOrb).observe($('welcome'),{attributes:true,attributeFilter:['hidden']});
reduced.addEventListener('change',toggleOrb);
toggleOrb();
