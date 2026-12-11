const state = {
  datasets: [],
  activeDataset: "finance",
  summary: null,
  anatomy: null,
  selectedNodeId: null,
  showAlpha: true,
  viewBox: { x: 0, y: 0, w: 960, h: 540 },
  chatTurns: [],
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function esc(str) {
  if (str === null || str === undefined) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function loadingBanner(text) {
  return `<div class="loading-banner"><span class="spinner" aria-hidden="true"></span><span>${esc(text)}</span></div>`;
}

async function apiGet(url) {
  const res = await fetch(url);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || res.statusText);
  }
  return res.json();
}

async function apiPost(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || res.statusText);
  }
  return res.json();
}

// ---------------------------------------------------------------------------
// Initialization & Navigation
// ---------------------------------------------------------------------------
async function init() {
  bindTabs();
  bindControls();

  const meta = await apiGet("/api/datasets");
  state.datasets = meta.datasets.filter((d) => d.exists);

  const dsSelect = $("#dataset-select");
  dsSelect.innerHTML = state.datasets
    .map((d) => `<option value="${esc(d.key)}">${esc(d.title)}</option>`)
    .join("");

  if (state.datasets.length > 0) {
    state.activeDataset = state.datasets[0].key;
    dsSelect.value = state.activeDataset;
  }

  $("#pill-device").textContent = meta.system.cuda_available
    ? `CPU Search · CUDA (${meta.system.gpu_name.replace("NVIDIA GeForce ", "")})`
    : "CPU Search & Indexing";

  await onDatasetChange(state.activeDataset);
}

function bindTabs() {
  $$(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      $$(".nav-tab").forEach((b) => b.classList.toggle("active", b === btn));
      $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
      if (target === "corpus" && !$("#corpus-results").dataset.loaded) {
        loadCorpusNodes();
      }
    });
  });
}

function bindControls() {
  $("#dataset-select").addEventListener("change", (e) => onDatasetChange(e.target.value));
  $("#toggle-alpha-edges").addEventListener("change", (e) => {
    state.showAlpha = e.target.checked;
    renderTreeSvg();
  });
  $("#btn-fit-tree").addEventListener("click", () => {
    state.viewBox = { x: 0, y: 0, w: 960, h: 540 };
    applySvgViewBox();
  });

  $("#sample-doc-select").addEventListener("change", (e) => renderSampleDoc(e.target.value));

  // Search sliders
  $("#param-beam").addEventListener("input", (e) => ($("#val-beam").textContent = e.target.value));
  $("#param-div").addEventListener("input", (e) => ($("#val-div").textContent = Number(e.target.value).toFixed(2)));
  $("#param-damp").addEventListener("input", (e) => ($("#val-damp").textContent = Number(e.target.value).toFixed(2)));

  $("#search-preset").addEventListener("change", (e) => {
    if (e.target.value !== "__custom__") $("#search-query").value = e.target.value;
  });
  $("#bench-preset").addEventListener("change", (e) => {
    if (e.target.value !== "__custom__") $("#bench-query").value = e.target.value;
  });

  $("#btn-run-search").addEventListener("click", runInteractiveSearch);
  $("#btn-run-bench").addEventListener("click", runCompareBenchmark);
  $("#btn-run-batch").addEventListener("click", runBatchBenchmark);
  $("#btn-run-race").addEventListener("click", runHardwareRace);
  $("#btn-run-cuda-only").addEventListener("click", () => runSingleBuild("cuda"));
  $("#btn-run-cpu-only").addEventListener("click", () => runSingleBuild("cpu"));
  $("#llm-chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runLlmComparison();
  });
  $("#btn-clear-chat").addEventListener("click", clearLlmChat);
  $("#btn-corpus-filter").addEventListener("click", loadCorpusNodes);
  $("#corpus-search").addEventListener("keydown", (e) => {
    if (e.key === "Enter") loadCorpusNodes();
  });

  initSvgPanZoom();
}

async function onDatasetChange(datasetKey) {
  state.activeDataset = datasetKey;
  $("#pill-nodes").textContent = "Loading tree...";

  const cfg = state.datasets.find((d) => d.key === datasetKey);
  syncPresetSelects(cfg ? cfg.sample_questions : []);

  try {
    const summary = await apiGet(`/api/tree/summary?dataset=${encodeURIComponent(datasetKey)}`);
    const anatomy = await apiGet(`/api/tree/anatomy?dataset=${encodeURIComponent(datasetKey)}&max_nodes=120`);

    state.summary = summary;
    state.anatomy = anatomy;
    $("#pill-nodes").textContent = `${summary.n_nodes.toLocaleString()} nodes · ${summary.load_seconds}s load`;

    renderAnatomyKpis(summary, anatomy);
    renderTreeSvg();
    populateSampleDocs(anatomy.sample_docs);

    // Inspect ROOT node by default
    const root = anatomy.nodes.find((n) => n.node_id === "ROOT") || anatomy.nodes[0];
    if (root) selectNode(root.node_id);

    // Refresh corpus tab if active
    $("#corpus-results").dataset.loaded = "";
    if ($("#tab-corpus").classList.contains("active")) {
      loadCorpusNodes();
    }
  } catch (err) {
    $("#pill-nodes").textContent = `Load error: ${err.message}`;
  }
}

function syncPresetSelects(questions) {
  const opts = questions.map((q) => `<option value="${esc(q)}">${esc(q)}</option>`).join("") +
    `<option value="__custom__">Custom Question</option>`;
  $("#search-preset").innerHTML = opts;
  $("#bench-preset").innerHTML = opts;
  if (questions.length > 0) {
    $("#search-query").value = questions[0];
    $("#bench-query").value = questions[0];
  }
  const cfg = state.datasets.find((d) => d.key === state.activeDataset);
  const pill = $("#llm-dataset-pill");
  if (pill && cfg) pill.textContent = cfg.short_title || cfg.title;
  const sug = $("#llm-suggestions");
  if (sug) {
    sug.innerHTML = questions.slice(0, 4).map((q) =>
      `<button type="button" class="chat-chip" data-prompt="${esc(q)}">${esc(q)}</button>`
    ).join("");
    sug.querySelectorAll(".chat-chip").forEach((btn) => {
      btn.addEventListener("click", () => runLlmComparison(btn.dataset.prompt));
    });
  }
}

// ---------------------------------------------------------------------------
// Tab 1: Sample Data & Tree Anatomy
// ---------------------------------------------------------------------------
function renderAnatomyKpis(summary, anatomy) {
  const levelParts = Object.entries(summary.level_counts)
    .map(([lvl, cnt]) => `L${lvl}:${cnt}`)
    .join(" · ");

  $("#anatomy-kpis").innerHTML = `
    <div class="kpi-box">
      <div class="kpi-label">Total Nodes</div>
      <div class="kpi-val mono">${summary.n_nodes.toLocaleString()}</div>
    </div>
    <div class="kpi-box">
      <div class="kpi-label">Leaf Chunks (L0)</div>
      <div class="kpi-val mono">${summary.n_leaves.toLocaleString()}</div>
    </div>
    <div class="kpi-box">
      <div class="kpi-label">Abstract Summaries</div>
      <div class="kpi-val mono">${summary.n_abstracts.toLocaleString()}</div>
    </div>
    <div class="kpi-box">
      <div class="kpi-label">Lateral Alpha-Links</div>
      <div class="kpi-val mono">${summary.n_alpha_links.toLocaleString()}</div>
    </div>
    <div class="kpi-box">
      <div class="kpi-label">Tree Depth / Tiers</div>
      <div class="kpi-val mono">${summary.depth} <span class="small muted">(${esc(levelParts)})</span></div>
    </div>
  `;

  $("#tree-render-note").textContent = anatomy.truncated
    ? `Showing top ${anatomy.rendered_nodes} of ${anatomy.total_nodes.toLocaleString()} nodes for clarity. Select Tier 1 or Tier 2 to see every leaf, or use Corpus Explorer to search all nodes.`
    : `Showing all ${anatomy.rendered_nodes} nodes. Drag to pan, scroll to zoom, click any node to inspect.`;
}

function renderTreeSvg() {
  const svg = $("#hat-tree-svg");
  const anatomy = state.anatomy;
  if (!anatomy || !anatomy.nodes.length) {
    svg.innerHTML = "";
    return;
  }

  const width = 960;
  const height = 540;
  const byLevel = new Map();
  let maxLvl = 0;

  anatomy.nodes.forEach((n) => {
    maxLvl = Math.max(maxLvl, n.level);
    if (!byLevel.has(n.level)) byLevel.set(n.level, []);
    byLevel.get(n.level).push(n);
  });

  // Sort nodes inside each level so children group cleanly beneath parents
  const nodeMap = new Map(anatomy.nodes.map((n) => [n.node_id, n]));
  const positions = new Map();
  const levelsDesc = Array.from(byLevel.keys()).sort((a, b) => b - a);
  const topPad = 48;
  const bottomPad = 48;
  const rowSpan = levelsDesc.length > 1 ? (height - topPad - bottomPad) / (levelsDesc.length - 1) : 0;

  levelsDesc.forEach((lvl, rowIdx) => {
    const list = byLevel.get(lvl);
    // Order by parent x position if parent already placed
    if (rowIdx > 0) {
      list.sort((a, b) => {
        const pxA = positions.get(a.parent_id)?.x ?? 0;
        const pxB = positions.get(b.parent_id)?.x ?? 0;
        return pxA - pxB || a.node_id.localeCompare(b.node_id);
      });
    }
    const y = levelsDesc.length === 1 ? height / 2 : topPad + rowIdx * rowSpan;
    const xPad = 96;
    const xRightPad = 48;
    const availW = width - xPad - xRightPad;
    list.forEach((n, idx) => {
      const x = list.length === 1 ? width / 2 : xPad + (idx / (list.length - 1)) * availW;
      positions.set(n.node_id, { x, y, node: n });
    });
  });

  const parts = [];

  // Level horizontal guide lines & labels
  levelsDesc.forEach((lvl, rowIdx) => {
    const y = levelsDesc.length === 1 ? height / 2 : topPad + rowIdx * rowSpan;
    const tierName = lvl === 0 ? "L0 Leaves" : lvl === maxLvl ? `L${lvl} ROOT` : `L${lvl} Abstracts`;
    parts.push(`<line x1="12" y1="${y}" x2="${width - 12}" y2="${y}" stroke="#1c212d" stroke-width="1" />`);
    parts.push(`<text x="14" y="${y - 8}" fill="#6b7280" font-size="10.5" font-family="JetBrains Mono, monospace">${esc(tierName)}</text>`);
  });

  // Tree hierarchy edges
  anatomy.tree_edges.forEach((e) => {
    const a = positions.get(e.source);
    const b = positions.get(e.target);
    if (!a || !b) return;
    const isSelected = state.selectedNodeId === e.source || state.selectedNodeId === e.target;
    const stroke = isSelected ? "#3b82f6" : "#2c3447";
    const sw = isSelected ? 1.8 : 1.1;
    const midY = (a.y + b.y) / 2;
    parts.push(`<path d="M ${a.x} ${a.y} C ${a.x} ${midY}, ${b.x} ${midY}, ${b.x} ${b.y}" fill="none" stroke="${stroke}" stroke-width="${sw}" />`);
  });

  // Lateral alpha-edges
  if (state.showAlpha) {
    anatomy.alpha_edges.forEach((e) => {
      const a = positions.get(e.source);
      const b = positions.get(e.target);
      if (!a || !b) return;
      const isSelected = state.selectedNodeId === e.source || state.selectedNodeId === e.target;
      const curveY = a.y - 24;
      const opacity = isSelected ? 0.95 : 0.45;
      const sw = isSelected ? 2.0 : 1.2;
      parts.push(
        `<path d="M ${a.x} ${a.y} Q ${(a.x + b.x) / 2} ${curveY}, ${b.x} ${b.y}" fill="none" stroke="#f59e0b" stroke-width="${sw}" stroke-dasharray="4 3" opacity="${opacity}" />`
      );
    });
  }

  // Nodes
  positions.forEach(({ x, y, node }) => {
    const isSel = state.selectedNodeId === node.node_id;
    const radius = node.node_id === "ROOT" ? 13 : node.is_leaf ? 7 : 10;
    const fill = node.node_id === "ROOT" ? "#3b82f6" : node.is_leaf ? "#475569" : "#0ea5e9";
    const stroke = isSel ? "#22c55e" : "#0b0d11";
    const sw = isSel ? 3 : 1.5;

    const shortLabel = node.node_id === "ROOT"
      ? "ROOT"
      : node.is_leaf
      ? (node.label || node.node_id).slice(0, 10)
      : node.node_id;

    parts.push(`
      <g class="tree-node-g" data-nid="${esc(node.node_id)}" style="cursor:pointer;">
        <circle cx="${x}" cy="${y}" r="${radius}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" />
        <title>${esc(node.node_id)} (${esc(node.label)})</title>
        ${(!node.is_leaf || isSel || positions.size <= 45) ? `<text x="${x}" y="${y + radius + 13}" text-anchor="middle" fill="${isSel ? "#f3f4f6" : "#9ca3af"}" font-size="10" font-family="JetBrains Mono, monospace">${esc(shortLabel)}</text>` : ""}
      </g>
    `);
  });

  svg.innerHTML = parts.join("");
  applySvgViewBox();

  $$(".tree-node-g").forEach((g) => {
    g.addEventListener("click", (ev) => {
      ev.stopPropagation();
      selectNode(g.dataset.nid);
    });
  });
}

function applySvgViewBox() {
  const { x, y, w, h } = state.viewBox;
  $("#hat-tree-svg").setAttribute("viewBox", `${x} ${y} ${w} ${h}`);
}

function initSvgPanZoom() {
  const svg = $("#hat-tree-svg");
  let dragging = false;
  let start = { x: 0, y: 0 };

  svg.addEventListener("mousedown", (e) => {
    if (e.target.closest(".tree-node-g")) return;
    dragging = true;
    start = { x: e.clientX, y: e.clientY };
  });

  window.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    const rect = svg.getBoundingClientRect();
    const dx = ((e.clientX - start.x) / Math.max(1, rect.width)) * state.viewBox.w;
    const dy = ((e.clientY - start.y) / Math.max(1, rect.height)) * state.viewBox.h;
    state.viewBox.x -= dx;
    state.viewBox.y -= dy;
    start = { x: e.clientX, y: e.clientY };
    applySvgViewBox();
  });

  window.addEventListener("mouseup", () => {
    dragging = false;
  });

  svg.addEventListener("wheel", (e) => {
    e.preventDefault();
    const scale = e.deltaY > 0 ? 1.12 : 0.89;
    const newW = Math.min(2400, Math.max(240, state.viewBox.w * scale));
    const newH = Math.min(1350, Math.max(135, state.viewBox.h * scale));
    state.viewBox.x += (state.viewBox.w - newW) / 2;
    state.viewBox.y += (state.viewBox.h - newH) / 2;
    state.viewBox.w = newW;
    state.viewBox.h = newH;
    applySvgViewBox();
  }, { passive: false });
}

async function selectNode(nodeId) {
  state.selectedNodeId = nodeId;
  renderTreeSvg();

  let node = state.anatomy?.nodes.find((n) => n.node_id === nodeId);
  if (!node) {
    node = await apiGet(`/api/tree/node/${encodeURIComponent(nodeId)}?dataset=${encodeURIComponent(state.activeDataset)}`);
  }

  $("#insp-level").textContent = node.is_leaf ? "Level 0 · Leaf Chunk" : `Level ${node.level} · Abstract`;

  const keywords = (node.metadata?.keywords || []).map((k) => `<span class="chip">${esc(k)}</span>`).join("");
  const crossLinks = (node.cross_links || []).map((l) =>
    `<span class="chip chip-link mono" data-jump="${esc(l.target_id)}">${esc(l.target_id)} (cos=${l.score}, ${esc(l.relation)})</span>`
  ).join("");
  const childrenChips = (node.children_ids || []).slice(0, 14).map((cid) =>
    `<span class="chip chip-link mono" data-jump="${esc(cid)}">${esc(cid)}</span>`
  ).join("");

  const maxAbs = Math.max(0.01, ...(node.embedding_preview || [0.1]).map((v) => Math.abs(v)));
  const vecBars = (node.embedding_preview || []).map((v) => {
    const h = Math.max(12, Math.round((Math.abs(v) / maxAbs) * 100));
    const color = v >= 0 ? "#3b82f6" : "#f59e0b";
    return `<div class="vec-bar" style="height:${h}%;background:${color}" title="${v}"></div>`;
  }).join("");

  const metaLines = [
    node.doc_id ? `doc_id: ${node.doc_id}` : null,
    node.source_docs?.length ? `source_docs (${(node.source_doc_count ?? node.source_docs.length).toLocaleString()}): ${node.source_docs.slice(0, 6).join(", ")}${(node.source_doc_count ?? node.source_docs.length) > 6 ? "..." : ""}` : null,
    node.metadata?.section ? `section: ${node.metadata.section}` : null,
    node.metadata?.summary_method ? `summary_method: ${node.metadata.summary_method}` : null,
    node.metadata?.cluster_cohesion !== undefined ? `cluster_cohesion: ${node.metadata.cluster_cohesion}` : null,
    node.parent_id ? `parent_id: ${node.parent_id}` : "parent_id: None (Root)",
  ].filter(Boolean).join("\n");

  $("#inspector-body").innerHTML = `
    <div class="insp-section">
      <div class="insp-title">Node Identity</div>
      <div class="mono" style="font-weight:600;word-break:break-all;">${esc(node.node_id)}</div>
      <div class="small muted mt-12" style="white-space:pre-line;">${esc(metaLines)}</div>
    </div>

    <div class="insp-section">
      <div class="insp-title">Stored Text Payload</div>
      <div class="insp-text">${esc(node.text)}</div>
    </div>

    ${keywords ? `
    <div class="insp-section">
      <div class="insp-title">Extracted Topic Keywords</div>
      <div class="chip-list">${keywords}</div>
    </div>` : ""}

    ${childrenChips ? `
    <div class="insp-section">
      <div class="insp-title">Child Nodes (${node.children_ids.length})</div>
      <div class="chip-list">${childrenChips}</div>
    </div>` : ""}

    <div class="insp-section">
      <div class="insp-title">Lateral &alpha;-Cross-Links (${node.cross_links?.length || 0})</div>
      <div class="chip-list">${crossLinks || '<span class="muted small">None attached to this node</span>'}</div>
    </div>

    ${node.embedding_dim ? `
    <div class="insp-section">
      <div class="insp-title">Dense Vector (dim=${node.embedding_dim}, L2=${node.embedding_norm})</div>
      <div class="vec-bars">${vecBars}</div>
      <div class="mono small muted mt-12">First 16 dims: [${node.embedding_preview.slice(0, 6).join(", ")}, ...]</div>
    </div>` : ""}
  `;

  $$("[data-jump]").forEach((el) => {
    el.addEventListener("click", () => selectNode(el.dataset.jump));
  });
}

function populateSampleDocs(docs) {
  const sel = $("#sample-doc-select");
  if (!docs || docs.length === 0) {
    sel.innerHTML = `<option value="">No sample docs</option>`;
    $("#sample-raw-text").textContent = "No documents available.";
    $("#sample-chunk-list").innerHTML = "";
    return;
  }
  sel.innerHTML = docs.map((d) => `<option value="${esc(d.doc_id)}">${esc(d.doc_id)}</option>`).join("");
  renderSampleDoc(docs[0].doc_id);
}

function renderSampleDoc(docId) {
  const doc = state.anatomy?.sample_docs.find((d) => d.doc_id === docId);
  if (!doc) return;
  $("#sample-doc-words").textContent = `· ${doc.word_count} words`;
  $("#sample-raw-text").textContent = doc.text;
  $("#sample-chunk-count").textContent = doc.chunks.length;
  $("#sample-chunk-list").innerHTML = doc.chunks.map((c, idx) => `
    <div class="chunk-item" data-nid="${esc(c.node_id)}">
      <div class="evidence-head">
        <span class="mono small accent-text">#${idx + 1} ${esc(c.node_id)}</span>
        <span class="badge-tag">${esc(c.metadata?.section || "chunk")}</span>
      </div>
      <p class="small" style="margin:0;color:var(--text-2);">${esc(c.text)}</p>
    </div>
  `).join("");

  $$("#sample-chunk-list .chunk-item").forEach((el) => {
    el.addEventListener("click", () => {
      selectNode(el.dataset.nid);
      $("#node-inspector").scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
  });
}

// ---------------------------------------------------------------------------
// Tab 2: Interactive Retrieval
// ---------------------------------------------------------------------------
async function runInteractiveSearch() {
  const query = $("#search-query").value.trim();
  if (!query) return;

  const btn = $("#btn-run-search");
  const origLabel = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Searching...";
  $("#search-status").textContent = "Running search...";
  $("#search-output").innerHTML = loadingBanner("Running retrieval across active knowledge tree...");

  try {
    const data = await apiPost("/api/search", {
      dataset: state.activeDataset,
      query,
      algorithm: $("#search-algo").value,
      k: Number($("#search-k").value) || 5,
      beam_width: Number($("#param-beam").value),
      diversity: Number($("#param-div").value),
      damping: Number($("#param-damp").value),
    });

    $("#search-status").textContent = `Query encoded in ${data.encode_ms} ms`;

    if (data.mode === "all") {
      const order = [
        { key: "hat", title: "HAT-RAG (Algorithm 4)", winner: true },
        { key: "flat", title: "Flat Dense RAG", winner: false },
        { key: "raptor", title: "RAPTOR Collapsed", winner: false },
        { key: "ppr", title: "Entity Graph PPR", winner: false },
      ];
      const cards = order.map(({ key, title, winner }) => {
        const r = data.results[key];
        const itemsHtml = r.results.map((item) => `
          <div style="padding:8px 0;border-bottom:1px solid var(--border);">
            <div class="evidence-head" style="margin-bottom:4px;">
              <span class="badge-tag">#${item.rank} ${esc(item.label)}</span>
              <span class="mono small">${item.score.toFixed(4)}</span>
            </div>
            <div class="small muted">${esc(item.text.slice(0, 120))}${item.text.length > 120 ? "..." : ""}</div>
          </div>
        `).join("");

        return `
          <div class="algo-card ${winner ? "winner" : ""}">
            <div>
              <div class="algo-card-head">
                <h3>${esc(title)}</h3>
                ${winner ? `<span class="pill pill-win">OURS</span>` : ""}
              </div>
              <div class="mt-12">
                <div class="stat-pair"><span class="muted">Search Latency</span><span class="mono">${r.latency_ms.toFixed(2)} ms</span></div>
                <div class="stat-pair"><span class="muted">Nodes Scored</span><span class="mono">${r.nodes_scored} / ${r.total_nodes}</span></div>
                <div class="stat-pair"><span class="muted">Pruned</span><span class="mono win-text">${r.pruned_pct.toFixed(1)}%</span></div>
              </div>
              <div class="mt-12">${itemsHtml}</div>
            </div>
          </div>
        `;
      }).join("");
      $("#search-output").innerHTML = `<div class="grid-4">${cards}</div>`;
    } else {
      const r = data.result;
      const evidenceHtml = r.results.map((item) => `
        <div class="evidence-card">
          <div class="evidence-head">
            <div>
              <span class="badge-tag">Rank #${item.rank}</span>
              <span class="badge-tag">${esc(item.label)}</span>
              <span class="small muted mono">${item.is_leaf ? "Leaf L0" : `Abstract L${item.level}`} · ${esc(item.node_id)}</span>
            </div>
            <span class="mono accent-text">score ${item.score.toFixed(4)}</span>
          </div>
          <p class="evidence-text">${esc(item.text)}</p>
        </div>
      `).join("");

      const traceHtml = r.trace?.length
        ? `<details class="card mt-16"><summary style="cursor:pointer;font-weight:600;">Algorithm Traversal Trace (${r.trace.length} steps)</summary><ul class="trace-list mono">${r.trace.map((t) => `<li>${esc(t)}</li>`).join("")}</ul></details>`
        : "";

      $("#search-output").innerHTML = `
        <div class="kpi-strip">
          <div class="kpi-box"><div class="kpi-label">Pure Search Latency</div><div class="kpi-val mono">${r.latency_ms.toFixed(2)} ms</div></div>
          <div class="kpi-box"><div class="kpi-label">Nodes Evaluated</div><div class="kpi-val mono">${r.nodes_scored} / ${r.total_nodes}</div></div>
          <div class="kpi-box"><div class="kpi-label">Search Space Pruned</div><div class="kpi-val mono win-text">${r.pruned_pct.toFixed(1)}%</div></div>
          <div class="kpi-box"><div class="kpi-label">Top Score</div><div class="kpi-val mono">${r.results[0]?.score.toFixed(4) ?? "0.0000"}</div></div>
        </div>
        <div>${evidenceHtml}</div>
        ${traceHtml}
        <details class="card mt-16">
          <summary style="cursor:pointer;font-weight:600;">Assembled Context Package C(R)</summary>
          <pre class="doc-pre mt-12">${esc(r.assembled_context)}</pre>
        </details>
      `;
    }
  } catch (err) {
    $("#search-output").innerHTML = `<div class="banner">${esc(err.message)}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = origLabel;
  }
}

// ---------------------------------------------------------------------------
// Tab 3: 4-Way Benchmark
// ---------------------------------------------------------------------------
async function runCompareBenchmark() {
  const query = $("#bench-query").value.trim();
  if (!query) return;
  const btn = $("#btn-run-bench");
  const origLabel = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Running Benchmark...";
  $("#bench-output").innerHTML = loadingBanner("Running 4-Way Benchmark (HAT-RAG vs. Flat Dense vs. RAPTOR vs. Entity Graph PPR)...");

  try {
    const data = await apiPost("/api/benchmark/compare", {
      dataset: state.activeDataset,
      query,
      k: Number($("#bench-k").value) || 5,
    });

    const hat = data.benchmarks.find((b) => b.key === "hat");
    const cardsHtml = data.benchmarks.map((b) => `
      <div class="algo-card ${b.is_winner ? "winner" : ""}">
        <div>
          <div class="algo-card-head">
            <h3>${esc(b.title)}</h3>
            ${b.is_winner ? `<span class="pill pill-win">WINNER</span>` : ""}
          </div>
          <div class="mt-12">
            <div class="stat-pair"><span class="muted">Pure Search</span><span class="mono">${b.latency_ms.toFixed(2)} ms</span></div>
            <div class="stat-pair"><span class="muted">Nodes Scored</span><span class="mono">${b.nodes_scored} / ${b.total_nodes}</span></div>
            <div class="stat-pair"><span class="muted">Pruned</span><span class="mono ${b.is_winner ? "win-text" : ""}">${b.pruned_pct.toFixed(1)}%</span></div>
            <div class="stat-pair"><span class="muted">Ref. Recall@5</span><span class="mono">${esc(b.recall_at_5)}</span></div>
            <div class="stat-pair"><span class="muted">Ref. Cross-Doc</span><span class="mono small">${esc(b.cross_doc)}</span></div>
          </div>
        </div>
        <div>
          <div class="insp-title" style="margin-top:8px;">Top Evidence</div>
          ${b.results.map((it) => `
            <div style="padding:6px 0;border-top:1px solid var(--border);">
              <div class="evidence-head" style="margin-bottom:2px;">
                <span class="badge-tag">#${it.rank} ${esc(it.label)}</span>
                <span class="mono small">${it.score.toFixed(3)}</span>
              </div>
              <div class="small muted">${esc(it.text.slice(0, 95))}...</div>
            </div>
          `).join("")}
        </div>
      </div>
    `).join("");

    $("#bench-output").innerHTML = `
      <div class="banner banner-win" style="margin-bottom:16px;">
        <strong>Sub-Linear Result (encode: ${data.encode_ms} ms):</strong>
        HAT-RAG evaluated <strong>${hat.nodes_scored}</strong> of ${data.total_nodes.toLocaleString()} nodes
        (<strong>${hat.pruned_pct.toFixed(1)}% pruned</strong>) in <strong>${hat.latency_ms.toFixed(2)} ms</strong>.
      </div>
      <div class="grid-4">${cardsHtml}</div>
    `;
  } catch (err) {
    $("#bench-output").innerHTML = `<div class="banner">${esc(err.message)}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = origLabel;
  }
}

async function runBatchBenchmark() {
  const btn = $("#btn-run-batch");
  const origLabel = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Running...";
  $("#batch-output").innerHTML = loadingBanner("Benchmarking Host CPU vs. NVIDIA CUDA batch GEMM...");
  try {
    const data = await apiPost("/api/benchmark/batch", {
      dataset: state.activeDataset,
      batch_size: Number($("#batch-size-select").value),
    });
    $("#batch-output").innerHTML = `
      <div class="kpi-strip" style="margin-bottom:0;">
        <div class="kpi-box"><div class="kpi-label">Host CPU (${data.batch_size} queries)</div><div class="kpi-val mono">${data.cpu_ms} ms</div></div>
        <div class="kpi-box"><div class="kpi-label">NVIDIA CUDA GEMM</div><div class="kpi-val mono accent-text">${data.gpu_ms !== null ? `${data.gpu_ms} ms` : "N/A"}</div></div>
        <div class="kpi-box"><div class="kpi-label">CUDA Speedup</div><div class="kpi-val mono win-text">${data.speedup !== null ? `${data.speedup}x faster` : "CPU only"}</div></div>
      </div>
    `;
  } catch (err) {
    $("#batch-output").innerHTML = `<div class="banner">${esc(err.message)}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = origLabel;
  }
}

// ---------------------------------------------------------------------------
// Tab 4: CUDA Indexing & Live SSE Hardware Race
// ---------------------------------------------------------------------------
function renderRaceCards({ gpuState, cpuState, summaryText = "", errorText = "" }) {
  const renderCard = (idPrefix, title, s, accentClass) => `
    <div class="race-card ${s.winner ? "winner" : ""}">
      <div class="algo-card-head">
        <h3>${esc(title)}</h3>
        <span class="pill ${s.winner ? "pill-win" : "pill-muted"}">${esc(s.badge)}</span>
      </div>
      <div id="${idPrefix}-time" class="race-time mono ${accentClass}">${esc(s.timeText)}</div>
      <div class="small muted">${esc(s.detail)}</div>
    </div>
  `;

  $("#race-output").innerHTML = `
    <div class="grid-2">
      ${renderCard("race-gpu", "NVIDIA CUDA GPU", gpuState, "accent-text")}
      ${renderCard("race-cpu", "Host CPU Vector", cpuState, "")}
    </div>
    ${summaryText ? `<div class="banner banner-win mt-16">${summaryText}</div>` : ""}
    ${errorText ? `<div class="banner mt-16" style="border-color: rgba(245,158,11,0.5); color:#fbbf24;">${esc(errorText)}</div>` : ""}
  `;
}

function setBuildButtonsDisabled(disabled) {
  ["#btn-run-race", "#btn-run-cuda-only", "#btn-run-cpu-only"].forEach((s) => {
    const el = $(s);
    if (el) el.disabled = disabled;
  });
}

function runHardwareRace() {
  setBuildButtonsDisabled(true);

  const tier = $("#build-tier").value;
  const summarizer = $("#build-summarizer").value;
  const alpha = $("#build-alpha").value;

  const gpuState = { badge: "Initializing...", timeText: "0.00s", detail: "Preparing corpus chunks...", winner: false };
  const cpuState = { badge: "Queued", timeText: "--", detail: "Waiting for isolated CPU benchmark...", winner: false };
  renderRaceCards({ gpuState, cpuState });

  let timerId = null;
  let activeStart = null;
  let activeTarget = null;
  let activeTimeId = null;
  let finishedCleanly = false;

  const startTicker = (targetState, timeElId) => {
    clearInterval(timerId);
    activeStart = performance.now();
    activeTarget = targetState;
    activeTimeId = timeElId;
    timerId = setInterval(() => {
      activeTarget.timeText = `${((performance.now() - activeStart) / 1000).toFixed(2)}s`;
      const el = $(`#${activeTimeId}`);
      if (el) el.textContent = activeTarget.timeText;
    }, 80);
  };

  const url = `/api/build/race?tier=${encodeURIComponent(tier)}&summarizer=${encodeURIComponent(summarizer)}&alpha=${encodeURIComponent(alpha)}`;
  const es = new EventSource(url);

  es.addEventListener("init", (ev) => {
    const d = JSON.parse(ev.data);
    if (d.chunks > 0) {
      gpuState.detail = `Chunked ${d.chunks.toLocaleString()} leaves · warming CUDA embedder...`;
      renderRaceCards({ gpuState, cpuState });
    }
  });

  es.addEventListener("gpu_start", () => {
    gpuState.badge = "Running on CUDA";
    gpuState.detail = "Batch transformer embedding + Tensor Core k-means & topk alpha-links...";
    renderRaceCards({ gpuState, cpuState });
    startTicker(gpuState, "race-gpu-time");
  });

  es.addEventListener("gpu_done", (ev) => {
    clearInterval(timerId);
    const d = JSON.parse(ev.data);
    gpuState.badge = "Completed";
    gpuState.timeText = `${d.seconds.toFixed(2)}s`;
    gpuState.detail = `${d.nodes} nodes · ${d.links} alpha-links (embed ${d.phases.embed_s}s, cluster ${d.phases.cluster_s}s)`;
    renderRaceCards({ gpuState, cpuState });
  });

  es.addEventListener("cpu_start", () => {
    cpuState.badge = "Running on CPU";
    cpuState.detail = "Executing Host CPU transformer batches and vector clustering...";
    renderRaceCards({ gpuState, cpuState });
    startTicker(cpuState, "race-cpu-time");
  });

  es.addEventListener("cpu_done", (ev) => {
    clearInterval(timerId);
    const d = JSON.parse(ev.data);
    cpuState.badge = "Completed";
    cpuState.timeText = `${d.seconds.toFixed(2)}s`;
    cpuState.detail = `${d.nodes} nodes · ${d.links} alpha-links (embed ${d.phases.embed_s}s, cluster ${d.phases.cluster_s}s)`;
    renderRaceCards({ gpuState, cpuState });
  });

  es.addEventListener("build_error", (ev) => {
    finishedCleanly = true;
    clearInterval(timerId);
    es.close();
    setBuildButtonsDisabled(false);
    const d = JSON.parse(ev.data);
    gpuState.badge = gpuState.badge === "Completed" ? "Completed" : "Stopped";
    cpuState.badge = cpuState.badge === "Completed" ? "Completed" : "Stopped";
    renderRaceCards({ gpuState, cpuState, errorText: d.error || "Build race failed." });
  });

  es.addEventListener("complete", (ev) => {
    finishedCleanly = true;
    clearInterval(timerId);
    es.close();
    setBuildButtonsDisabled(false);
    const d = JSON.parse(ev.data);
    gpuState.winner = d.winner === "gpu";
    cpuState.winner = d.winner === "cpu";
    if (gpuState.winner) gpuState.badge = "WINNER";
    if (cpuState.winner) cpuState.badge = "WINNER";

    const msg = d.winner === "gpu"
      ? `<strong>NVIDIA CUDA finished in ${d.gpu.seconds.toFixed(2)}s</strong> — <strong>${d.speedup}x faster</strong> than Host CPU (${d.cpu.seconds.toFixed(2)}s).`
      : `Host CPU finished in ${d.cpu.seconds.toFixed(2)}s vs CUDA ${d.gpu.seconds.toFixed(2)}s.`;
    renderRaceCards({ gpuState, cpuState, summaryText: msg });
  });

  es.onerror = () => {
    if (finishedCleanly) return;
    clearInterval(timerId);
    es.close();
    setBuildButtonsDisabled(false);
    renderRaceCards({
      gpuState,
      cpuState,
      errorText: "Hardware race stream disconnected unexpectedly. Check server logs or try Hybrid/Extractive mode.",
    });
  };
}

async function runSingleBuild(device) {
  setBuildButtonsDisabled(true);
  $("#race-output").innerHTML = `<div class="banner banner-info">Building ${esc($("#build-tier").value)} on ${device.toUpperCase()}...</div>`;
  try {
    const res = await apiPost("/api/build/single", {
      tier: $("#build-tier").value,
      device,
      summarizer: $("#build-summarizer").value,
      alpha: Number($("#build-alpha").value) || 0.65,
    });
    $("#race-output").innerHTML = `
      <div class="banner banner-win">
        Built <strong>${esc(res.tier)}</strong> (${res.chunks} chunks -> ${res.nodes} nodes, ${res.links} &alpha;-links) on
        <span class="mono">${esc(res.device)}</span> in <strong>${res.seconds.toFixed(2)}s</strong>.
      </div>
    `;
  } catch (err) {
    $("#race-output").innerHTML = `<div class="banner">${esc(err.message)}</div>`;
  } finally {
    setBuildButtonsDisabled(false);
  }
}

// ---------------------------------------------------------------------------
// Tab 5: Corpus Explorer
// ---------------------------------------------------------------------------
async function loadCorpusNodes() {
  const search = $("#corpus-search").value.trim();
  const lvl = $("#corpus-level").value;
  $("#corpus-results").innerHTML = loadingBanner("Filtering tree nodes...");
  const params = new URLSearchParams({ dataset: state.activeDataset, limit: "60" });
  if (search) params.set("search", search);
  if (lvl !== "") params.set("level", lvl);

  const data = await apiGet(`/api/corpus?${params.toString()}`);
  $("#corpus-results").dataset.loaded = "1";

  const cards = data.nodes.map((n) => `
    <div class="evidence-card" style="cursor:pointer;" data-inspect="${esc(n.node_id)}">
      <div class="evidence-head">
        <div>
          <span class="badge-tag">${n.is_leaf ? "Leaf L0" : `Abstract L${n.level}`}</span>
          <span class="badge-tag">${esc(n.label)}</span>
          <span class="mono small muted">${esc(n.node_id)}</span>
        </div>
        <span class="small muted mono">${n.cross_links.length} &alpha;-links</span>
      </div>
      <p class="evidence-text small">${esc(n.text)}</p>
    </div>
  `).join("");

  $("#corpus-results").innerHTML = `
    <div class="muted small" style="margin-bottom:12px;">Showing ${data.count} matching nodes out of ${data.total_nodes.toLocaleString()} (click any node to inspect in Sample &amp; Tree Anatomy)</div>
    ${cards || '<div class="banner">No matching nodes found.</div>'}
  `;

  $$("[data-inspect]").forEach((el) => {
    el.addEventListener("click", async () => {
      $$(".nav-tab")[0].click();
      await selectNode(el.dataset.inspect);
    });
  });
}

// ---------------------------------------------------------------------------
// Tab 6: LLM Grounding Check (ChatGPT-style Split Window)
// ---------------------------------------------------------------------------
function renderInlineMd(s) {
  let out = esc(s);
  out = out.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  out = out.replace(/\*([^*]+?)\*/g, "<em>$1</em>");
  out = out.replace(/`([^`]+?)`/g, '<code class="mono">$1</code>');
  out = out.replace(/\[(\d{1,2})\]/g, '<span class="cite-chip">[$1]</span>');
  return out;
}

function renderMarkdown(text) {
  const lines = String(text || "").replace(/\r\n/g, "\n").split("\n");
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i].trim();
    if (!line) { i++; continue; }

    // Markdown table
    if (line.startsWith("|") && i + 1 < lines.length && /^\|[\s:|-]+\|?$/.test(lines[i + 1].trim())) {
      const parseRow = (r) => r.replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
      const headers = parseRow(line);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        rows.push(parseRow(lines[i].trim()));
        i++;
      }
      out.push(`<table><thead><tr>${headers.map((h) => `<th>${renderInlineMd(h)}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${renderInlineMd(c)}</td>`).join("")}</tr>`).join("")}</tbody></table>`);
      continue;
    }

    // Bullet list
    if (/^[-*]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
        items.push(`<li>${renderInlineMd(lines[i].trim().replace(/^[-*]\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ul>${items.join("")}</ul>`);
      continue;
    }

    // Headings
    if (/^#{1,4}\s+/.test(line)) {
      out.push(`<h4>${renderInlineMd(line.replace(/^#{1,4}\s+/, ""))}</h4>`);
      i++;
      continue;
    }

    out.push(`<p>${renderInlineMd(line)}</p>`);
    i++;
  }
  return out.join("");
}

function clearLlmChat() {
  state.chatTurns = [];
  renderLlmChat();
}

function renderLlmChat() {
  const hasTurns = state.chatTurns.length > 0;
  $("#llm-welcome").classList.toggle("hidden", hasTurns);
  $("#llm-split").classList.toggle("hidden", !hasTurns);
  if (!hasTurns) return;

  const rawHtml = [];
  const ragHtml = [];

  for (const t of state.chatTurns) {
    rawHtml.push(`<div class="chat-msg-user">${esc(t.query)}</div>`);
    ragHtml.push(`<div class="chat-msg-user">${esc(t.query)}</div>`);

    if (t.pending) {
      rawHtml.push(`<div class="chat-msg-assistant muted">Thinking...</div>`);
      ragHtml.push(`<div class="chat-msg-assistant muted">Retrieving HAT-RAG evidence &amp; generating...</div>`);
      continue;
    }

    if (t.error) {
      rawHtml.push(`<div class="chat-msg-assistant" style="color:#fbbf24;">${esc(t.error)}</div>`);
      ragHtml.push(`<div class="chat-msg-assistant" style="color:#fbbf24;">${esc(t.error)}</div>`);
      continue;
    }

    rawHtml.push(`
      <div class="chat-msg-assistant">
        <div class="chat-md">${renderMarkdown(t.raw.answer)}</div>
        <div class="chat-msg-meta">${t.raw.seconds.toFixed(2)}s · 0 sources</div>
      </div>
    `);

    const sourcesList = (t.rag.sources || []).map((s) => `
      <div class="chat-source-item">
        <div><span class="cite-chip">[${s.n}]</span> <strong>${esc(s.title)}</strong> <span class="muted mono">(${s.score.toFixed(3)})</span></div>
        <div class="muted" style="margin-top:4px;">${esc(s.text)}</div>
      </div>
    `).join("");

    ragHtml.push(`
      <div class="chat-msg-assistant">
        <div class="chat-md">${renderMarkdown(t.rag.answer)}</div>
        <div class="chat-msg-meta">Retrieval ${t.rag.retrieve_ms.toFixed(2)}ms · Gen ${t.rag.generate_seconds.toFixed(2)}s · ${(t.rag.sources || []).length} sources</div>
        ${sourcesList ? `<details class="chat-sources-details"><summary>View ${(t.rag.sources || []).length} retrieved sources</summary>${sourcesList}</details>` : ""}
      </div>
    `);
  }

  const rawEl = $("#chat-raw-list");
  const ragEl = $("#chat-rag-list");
  rawEl.innerHTML = rawHtml.join("");
  ragEl.innerHTML = ragHtml.join("");
  rawEl.scrollTop = rawEl.scrollHeight;
  ragEl.scrollTop = ragEl.scrollHeight;
}

async function runLlmComparison(promptOverride = null) {
  const input = $("#llm-query");
  const query = (promptOverride !== null ? promptOverride : input.value).trim();
  if (!query) return;

  input.value = "";
  const btn = $("#btn-run-llm");
  btn.disabled = true;

  const historyRaw = [];
  const historyRag = [];
  for (const t of state.chatTurns) {
    if (!t.pending && !t.error && t.raw && t.rag) {
      historyRaw.push({ role: "user", content: t.query }, { role: "assistant", content: t.raw.answer });
      historyRag.push({ role: "user", content: t.query }, { role: "assistant", content: t.rag.answer });
    }
  }

  const turn = { query, pending: true, raw: null, rag: null, error: null };
  state.chatTurns.push(turn);
  renderLlmChat();

  try {
    const data = await apiPost("/api/llm/compare", {
      dataset: state.activeDataset,
      query,
      provider: "groq",
      model: "openai/gpt-oss-20b",
      k: 6,
      history_raw: historyRaw,
      history_rag: historyRag,
    });
    turn.pending = false;
    turn.raw = data.raw_llm;
    turn.rag = data.hat_rag_llm;
  } catch (err) {
    turn.pending = false;
    turn.error = err.message;
  } finally {
    btn.disabled = false;
    renderLlmChat();
    input.focus();
  }
}

init().catch((err) => {
  console.error(err);
  $("#pill-nodes").textContent = "Server error";
});
