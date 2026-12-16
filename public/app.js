/* Document Q&A frontend: talks to the Flask API in app.py. */
(() => {
  'use strict';

  const SUGGESTIONS = [
    ['💡', 'What are the main findings of this document?'],
    ['✎', 'Summarize the key conclusions in a few sentences.'],
    ['⚑', 'What risks or limitations does it describe?'],
    ['✓', 'What does it recommend?'],
  ];

  const state = {
    documents: [],
    chunks: 0,
    messages: [],
    asking: false,
    uploading: false,
  };

  const $ = (id) => document.getElementById(id);
  const els = {
    sidebar: $('sidebar'),
    docList: $('docList'),
    sideStats: $('sideStats'),
    sidebarActions: $('sidebarActions'),
    confirmClear: $('confirmClear'),
    uploadBtn: $('uploadBtn'),
    fileInput: $('fileInput'),
    uploadStatus: $('uploadStatus'),
    removeAllBtn: $('removeAllBtn'),
    clearChatBtn: $('clearChatBtn'),
    hero: $('hero'),
    heroNote: $('heroNote'),
    suggestions: $('suggestions'),
    messages: $('messages'),
    chat: $('chat'),
    composer: $('composer'),
    question: $('question'),
    sendBtn: $('sendBtn'),
    toast: $('toast'),
    menuBtn: $('menuBtn'),
    sidebarClose: $('sidebarClose'),
    sidebarBackdrop: $('sidebarBackdrop'),
  };

  let toastTimer = null;

  // ---------- API ----------
  async function api(path, options = {}) {
    const response = await fetch(path, options);
    let data = null;
    try { data = await response.json(); } catch (_) { /* not JSON */ }
    if (!response.ok) {
      throw new Error((data && data.error) || `Request failed (${response.status})`);
    }
    return data;
  }

  // ---------- Helpers ----------
  function showToast(message, kind = '', duration = 3500) {
    clearTimeout(toastTimer);
    els.toast.textContent = message;
    els.toast.className = 'toast' + (kind ? ` ${kind}` : '');
    els.toast.hidden = false;
    toastTimer = setTimeout(() => { els.toast.hidden = true; }, duration);
  }

  function escapeHtml(value) {
    return String(value == null ? '' : value).replace(/[&<>"']/g, (ch) => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    }[ch]));
  }

  function inlineMarkdown(text) {
    return text
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  }

  // Small, safe renderer for the plain-text/few-format answers the model returns.
  function renderMarkdown(text) {
    const lines = escapeHtml(text).split(/\r?\n/);
    let html = '';
    let list = null;
    const closeList = () => {
      if (list) { html += `</${list}>`; list = null; }
    };

    for (const raw of lines) {
      const line = raw.trim();
      if (!line) { closeList(); continue; }

      let match;
      if ((match = line.match(/^[-*•]\s+(.*)$/))) {
        if (list !== 'ul') { closeList(); html += '<ul>'; list = 'ul'; }
        html += `<li>${inlineMarkdown(match[1])}</li>`;
        continue;
      }
      if ((match = line.match(/^\d+[.)]\s+(.*)$/))) {
        if (list !== 'ol') { closeList(); html += '<ol>'; list = 'ol'; }
        html += `<li>${inlineMarkdown(match[1])}</li>`;
        continue;
      }
      if ((match = line.match(/^#{1,6}\s+(.*)$/))) {
        closeList();
        html += `<p><strong>${inlineMarkdown(match[1])}</strong></p>`;
        continue;
      }
      closeList();
      html += `<p>${inlineMarkdown(line)}</p>`;
    }
    closeList();
    return html;
  }

  function setSidebar(open) {
    document.body.classList.toggle('sidebar-open', open);
  }

  // ---------- Library ----------
  function applyLibrary(data) {
    state.documents = Array.isArray(data.documents) ? data.documents : [];
    state.chunks = Number(data.chunks) || 0;
    renderLibrary();
    renderHero();
    renderComposer();
  }

  function renderLibrary() {
    const docs = state.documents;
    els.sideStats.textContent =
      `${docs.length} ${docs.length === 1 ? 'document' : 'documents'}, ` +
      `${state.chunks} indexed ${state.chunks === 1 ? 'passage' : 'passages'}`;

    els.docList.replaceChildren();
    if (!docs.length) {
      const empty = document.createElement('div');
      empty.className = 'doc-empty';
      empty.textContent = 'Nothing indexed yet. Add a PDF to get started.';
      els.docList.appendChild(empty);
    } else {
      for (const doc of docs) {
        const item = document.createElement('div');
        item.className = 'doc-item';

        const info = document.createElement('div');
        info.className = 'doc-info';

        const name = document.createElement('div');
        name.className = 'doc-name';
        name.title = doc.source;
        name.textContent = doc.source;

        const meta = document.createElement('div');
        meta.className = 'doc-meta';
        meta.textContent = `${doc.chunks} ${doc.chunks === 1 ? 'passage' : 'passages'}`;

        info.append(name, meta);

        const remove = document.createElement('button');
        remove.className = 'doc-remove';
        remove.type = 'button';
        remove.title = `Remove ${doc.source}`;
        remove.setAttribute('aria-label', `Remove ${doc.source}`);
        remove.textContent = '✕';
        remove.addEventListener('click', () => removeDocument(doc.source));

        item.append(info, remove);
        els.docList.appendChild(item);
      }
    }

    els.sidebarActions.hidden = !docs.length && !state.messages.length;
    els.confirmClear.hidden = true;
  }

  function renderHero() {
    const show = state.messages.length === 0;
    els.hero.hidden = !show;
    els.suggestions.replaceChildren();
    if (!show) return;

    if (state.documents.length) {
      const names = state.documents.map((d) => d.source).join(', ');
      els.heroNote.textContent = `Answering from: ${names}`;
      for (const [icon, text] of SUGGESTIONS) {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'suggestion';
        const iconSpan = document.createElement('span');
        iconSpan.className = 'icon';
        iconSpan.textContent = icon;
        const label = document.createElement('span');
        label.textContent = text;
        button.append(iconSpan, label);
        button.addEventListener('click', () => ask(text));
        els.suggestions.appendChild(button);
      }
    } else {
      els.heroNote.textContent =
        'No documents are indexed yet. Add a PDF in the library to start asking questions.';
    }
  }

  function renderComposer() {
    const hasDocs = state.chunks > 0;
    const disabled = !hasDocs || state.asking;
    els.question.disabled = disabled;
    els.sendBtn.disabled = disabled || !els.question.value.trim();
    els.question.placeholder = hasDocs
      ? 'Ask a question about your documents…'
      : 'Add a PDF to start asking questions';
  }

  function updateUploadButton() {
    els.uploadBtn.disabled = state.uploading;
    els.uploadBtn.textContent = state.uploading ? 'Uploading…' : '＋ Add PDFs';
  }

  function setUploadStatus(text) {
    els.uploadStatus.textContent = text || '';
    els.uploadStatus.hidden = !text;
  }

  async function refreshLibrary() {
    const data = await api('/api/documents');
    applyLibrary(data);
  }

  // ---------- Upload / delete ----------
  async function uploadFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length || state.uploading) return;

    state.uploading = true;
    updateUploadButton();
    let indexedTotal = 0;
    const warnings = [];

    for (let i = 0; i < files.length; i += 1) {
      const file = files[i];
      setUploadStatus(`Reading ${file.name}… (${i + 1}/${files.length})`);
      const body = new FormData();
      body.append('file', file);
      try {
        const data = await api('/api/documents', { method: 'POST', body });
        indexedTotal += Number(data.indexed) || 0;
        applyLibrary(data);
      } catch (error) {
        warnings.push(`${file.name}: ${error.message}`);
      }
    }

    setUploadStatus('');
    state.uploading = false;
    updateUploadButton();

    const parts = [];
    if (indexedTotal) parts.push(`Indexed ${indexedTotal} passages.`);
    if (warnings.length) parts.push(warnings.join(' '));
    if (!parts.length) parts.push('Nothing was indexed.');
    showToast(parts.join(' '), warnings.length ? 'warn' : 'ok', warnings.length ? 7000 : 3500);

    renderHero();
    renderComposer();
  }

  async function removeDocument(source) {
    try {
      const data = await api(`/api/documents/${encodeURIComponent(source)}`, {
        method: 'DELETE',
      });
      applyLibrary(data);
      showToast(`Removed ${source} (${data.removed} passages).`, 'ok');
    } catch (error) {
      showToast(error.message, 'warn', 6000);
    }
  }

  async function removeAllDocuments() {
    try {
      const data = await api('/api/documents', { method: 'DELETE' });
      applyLibrary(data);
      showToast(`Removed ${data.removed} passages. The index is empty.`, 'ok');
    } catch (error) {
      showToast(error.message, 'warn', 6000);
    }
  }

  // ---------- Messages ----------
  function buildSources(sources) {
    if (!sources || !sources.length) return null;

    const pagesByFile = new Map();
    for (const source of sources) {
      if (!source || !source.file) continue;
      if (!pagesByFile.has(source.file)) pagesByFile.set(source.file, new Set());
      pagesByFile.get(source.file).add(source.page);
    }
    if (!pagesByFile.size) return null;

    const wrap = document.createElement('div');
    wrap.className = 'cites';

    const label = document.createElement('div');
    label.className = 'label';
    label.textContent = 'Sources';
    wrap.appendChild(label);

    for (const [file, pages] of pagesByFile) {
      const sorted = Array.from(pages).sort((a, b) => {
        const na = Number(a);
        const nb = Number(b);
        if (!Number.isNaN(na) && !Number.isNaN(nb)) return na - nb;
        return String(a).localeCompare(String(b));
      });

      const chip = document.createElement('span');
      chip.className = 'cite';

      const fileEl = document.createElement('span');
      fileEl.className = 'file';
      fileEl.textContent = file;

      const pagesEl = document.createElement('span');
      pagesEl.className = 'pages';
      pagesEl.textContent = `${sorted.length === 1 ? 'page' : 'pages'} ${sorted.join(', ')}`;

      chip.append(fileEl, pagesEl);
      wrap.appendChild(chip);
    }
    return wrap;
  }

  function buildEvidence(evidence) {
    if (!evidence || !evidence.length) return null;

    const details = document.createElement('details');
    details.className = 'evidence';

    const summary = document.createElement('summary');
    summary.textContent = `Retrieved excerpts (${evidence.length})`;
    details.appendChild(summary);

    const body = document.createElement('div');
    body.className = 'evidence-body';

    evidence.forEach((item, index) => {
      const metadata = item.metadata || {};

      const head = document.createElement('div');
      head.className = 'evidence-head';
      head.textContent = `${index + 1}. ${metadata.source || 'Unknown'} — page ${metadata.page ?? '?'}`;

      const meta = document.createElement('div');
      meta.className = 'evidence-meta';
      const distance = typeof item.distance === 'number' ? item.distance.toFixed(4) : '—';
      meta.textContent = `Cosine distance ${distance} (lower is closer)`;

      const text = document.createElement('div');
      text.className = 'evidence-text';
      text.textContent = item.text || '';

      body.append(head, meta, text);
    });

    details.appendChild(body);
    return details;
  }

  function buildMessage(message) {
    const row = document.createElement('div');
    row.className = `msg ${message.role}`;

    if (message.role === 'user') {
      const bubble = document.createElement('div');
      bubble.className = 'bubble';
      bubble.textContent = message.content;
      row.appendChild(bubble);
      return row;
    }

    if (message.pending) {
      const typing = document.createElement('div');
      typing.className = 'typing';
      const spinner = document.createElement('span');
      spinner.className = 'spinner';
      const label = document.createElement('span');
      label.textContent = 'Reading the relevant pages…';
      typing.append(spinner, label);
      row.appendChild(typing);
      return row;
    }

    const answer = document.createElement('div');
    answer.className = 'answer';
    if (message.error) {
      answer.textContent = message.content;
    } else {
      answer.innerHTML = renderMarkdown(message.content);
    }
    row.appendChild(answer);

    const sources = buildSources(message.sources);
    if (sources) row.appendChild(sources);

    const evidence = buildEvidence(message.evidence);
    if (evidence) row.appendChild(evidence);

    return row;
  }

  function renderMessages() {
    els.messages.replaceChildren();
    for (const message of state.messages) {
      els.messages.appendChild(buildMessage(message));
    }
    els.sidebarActions.hidden = !state.documents.length && !state.messages.length;
    els.chat.scrollTop = els.chat.scrollHeight;
  }

  async function ask(rawQuestion) {
    const question = String(rawQuestion || '').trim();
    if (!question || state.asking || state.chunks === 0) return;

    state.asking = true;
    state.messages.push({ role: 'user', content: question });
    const pending = { role: 'assistant', pending: true };
    state.messages.push(pending);

    els.question.value = '';
    autosize();
    renderHero();
    renderComposer();
    renderMessages();

    try {
      const data = await api('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question }),
      });
      const index = state.messages.indexOf(pending);
      state.messages[index] = {
        role: 'assistant',
        content: data.answer || '',
        sources: data.sources || [],
        evidence: data.evidence || [],
      };
    } catch (error) {
      const index = state.messages.indexOf(pending);
      state.messages[index] = {
        role: 'assistant',
        content: `Couldn't generate an answer: ${error.message}\n\nCheck the Cloudflare settings (CF_ACCOUNT_ID, CF_API_TOKEN), then ask again.`,
        error: true,
      };
    }

    state.asking = false;
    renderHero();
    renderComposer();
    renderMessages();
    if (!els.question.disabled) els.question.focus();
  }

  // ---------- Composer ----------
  function autosize() {
    els.question.style.height = 'auto';
    els.question.style.height = `${Math.min(els.question.scrollHeight, 160)}px`;
  }

  els.question.addEventListener('input', () => {
    autosize();
    renderComposer();
  });

  els.question.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      ask(els.question.value);
    }
  });

  els.composer.addEventListener('submit', (event) => {
    event.preventDefault();
    ask(els.question.value);
  });

  // ---------- Library events ----------
  els.uploadBtn.addEventListener('click', () => {
    if (!state.uploading) els.fileInput.click();
  });

  els.fileInput.addEventListener('change', () => {
    const files = els.fileInput.files;
    uploadFiles(files);
    els.fileInput.value = '';
  });

  els.removeAllBtn.addEventListener('click', () => {
    els.confirmClear.hidden = false;
  });

  $('cancelClear').addEventListener('click', () => {
    els.confirmClear.hidden = true;
  });

  $('confirmClearYes').addEventListener('click', () => {
    els.confirmClear.hidden = true;
    removeAllDocuments();
  });

  els.clearChatBtn.addEventListener('click', () => {
    state.messages = [];
    renderHero();
    renderMessages();
    showToast('Conversation cleared.', 'ok');
  });

  // ---------- Sidebar (mobile) ----------
  els.menuBtn.addEventListener('click', () => setSidebar(true));
  els.sidebarClose.addEventListener('click', () => setSidebar(false));
  els.sidebarBackdrop.addEventListener('click', () => setSidebar(false));

  // ---------- Start ----------
  renderLibrary();
  renderHero();
  renderComposer();
  updateUploadButton();

  refreshLibrary().catch((error) => {
    showToast(`Could not load the library: ${error.message}`, 'warn', 7000);
  });
})();
