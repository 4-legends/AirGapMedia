"use strict";

const TRIAGE_PAGE_SIZE = 100;
const DUP_PAGE_SIZE = 25;

const state = {
  activeJobId: null,
  triageData: null,
  triageFilter: "all",
  triagePage: 1,
  triageSelected: new Set(),
  dupData: null,
  dupPage: 1,
  dupFilter: "all",
  dupGroupStatus: new Map(),
  dupDecisions: new Map(),
  upscaleMode: "upload",
  batchData: null,
  batchIsVideo: false,
  batchPage: 1,
  quarantineItems: [],
  quarantineTotal: 0,
  quarantineFilteredCount: 0,
  quarantineCategory: "all",
  quarantineCountsByCat: {},
  quarantinePage: 1,
  quarantineSelected: new Set(),
  quarantineAllMode: false,
  albumRoot: null,
  albumTotal: 0,
  albumTotalMedia: 0,
  albumUnlocatedCount: 0,
  albumPage: 1,
  albumPageItems: [],
  albumKnownIds: [],
  albumExcludedIds: new Set(),
  albumRenames: new Map(),
  albumExcludedFiles: new Map(),
  albumInspectId: null,
  albumInspectPage: 1,
};

const $ = (id) => document.getElementById(id);

function esc(val) {
  return String(val ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  let idx = 0;
  let val = bytes;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx++;
  }
  return `${val.toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`;
}

function showToast(msg, isError = false) {
  const el = $("toast");
  el.textContent = msg;
  el.style.borderColor = isError ? "var(--danger)" : "var(--accent)";
  el.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.add("hidden"), 4000);
}

async function apiJson(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

async function requestStopJob(jobId = null) {
  const target = jobId || state.activeJobId;
  const url = target ? `/api/jobs/${encodeURIComponent(target)}/cancel` : "/api/jobs/cancel";
  document.querySelectorAll(".stop-job-btn, #global-stop-btn").forEach((b) => {
    b.disabled = true;
    b.textContent = "Stopping...";
  });
  try {
    await apiJson(url, { method: "POST" });
    showToast("Stopping after current item...");
  } catch (err) {
    showToast(err.message, true);
  }
}

document.querySelectorAll(".stop-job-btn").forEach((btn) => {
  btn.addEventListener("click", () => requestStopJob());
});
$("global-stop-btn").addEventListener("click", () => requestStopJob());

async function pollJob(jobId, onProgress) {
  state.activeJobId = jobId;
  document.querySelectorAll(".stop-job-btn").forEach((b) => {
    b.disabled = false;
    b.textContent = "Stop";
  });
  try {
    while (true) {
      const job = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}`);
      if (onProgress) onProgress(job);
      if (job.status === "done") return job.result;
      if (job.status === "cancelled") {
        showToast("Stopped by user");
        return job.result || null;
      }
      if (job.status === "error") throw new Error(job.error || "Background job failed");
      await new Promise((r) => setTimeout(r, 400));
    }
  } finally {
    if (state.activeJobId === jobId) state.activeJobId = null;
    refreshStatus();
  }
}

function updateProgressUI(prefix, job) {
  $(`${prefix}-progress`).classList.remove("hidden");
  $(`${prefix}-stage`).textContent = job.stage || "Working...";
  const total = job.total || 0;
  const current = job.current || 0;
  $(`${prefix}-count`).textContent = total > 0 ? `${current} / ${total}` : "";
  const pct = total > 0 ? Math.min(100, Math.round((current / total) * 100)) : 25;
  $(`${prefix}-bar`).style.width = `${pct}%`;
  const stopBtn = $(`${prefix}-stop-btn`);
  if (stopBtn) {
    stopBtn.disabled = Boolean(job.cancel_requested);
    stopBtn.textContent = job.cancel_requested ? "Stopping..." : "Stop";
  }
}

function imageUrl(path, thumb = 1) {
  return `/api/image?path=${encodeURIComponent(path)}&thumb=${thumb}`;
}

function openLightbox(path, caption) {
  $("lightbox-caption").textContent = caption || path;
  $("lightbox-img").src = imageUrl(path, 0);
  $("lightbox-modal").classList.remove("hidden");
}

// --- Status & Navigation ---
async function refreshStatus() {
  try {
    const st = await apiJson("/api/status");
    const gpuCount = st.gpu?.count || 0;
    const gpuName = gpuCount
      ? `${gpuCount}× ${st.gpu.name} (${st.gpu.vram_free_mb || "?"} MB free)`
      : "CPU Mode";
    const modeTag = st.airgap_mode ? "AIRGAP OFFLINE" : "LOCAL";
    const totalModels = Object.keys(st.models || {}).length;
    const cachedCount = Object.values(st.models || {}).filter((m) => m.cached).length;
    const busy = st.active_job ? ` · BUSY: ${st.active_job.kind} (${st.active_job.stage})` : "";
    $("status-text").textContent = `${modeTag} · ${gpuName} · ${st.cpu_workers} CPU · ${cachedCount}/${totalModels} Models${busy}`;
    document.querySelector("#status-badge .dot").style.background = st.active_job ? "var(--warn)" : "var(--good)";
    const profEl = $("resource-profile");
    if (profEl && st.resource_profile && profEl.value !== st.resource_profile) {
      profEl.value = st.resource_profile;
    }
    if (profEl) {
      const bgOpt = profEl.querySelector('option[value="background"]');
      if (bgOpt) {
        bgOpt.textContent = gpuCount >= 2 ? "Background (1 GPU free)" : "Background (low CPU)";
      }
    }
    if (!refreshStatus._codecSynced && st.default_video_codec) {
      refreshStatus._codecSynced = true;
      const codecEl = $("up-video-codec");
      if (codecEl && st.available_video_codecs && !st.available_video_codecs.includes(codecEl.value)) {
        codecEl.value = st.default_video_codec;
      }
    }
    const globalStop = $("global-stop-btn");
    if (st.active_job && st.active_job.cancellable !== false) {
      globalStop.classList.remove("hidden");
      globalStop.disabled = Boolean(st.active_job.cancel_requested);
      globalStop.textContent = st.active_job.cancel_requested ? "Stopping..." : "Stop Task";
    } else {
      globalStop.classList.add("hidden");
    }
  } catch (err) {
    $("status-text").textContent = "Status unavailable";
  }
}
setInterval(refreshStatus, 3000);

$("resource-profile").addEventListener("change", async (e) => {
  const profile = e.target.value;
  try {
    const budget = await apiJson("/api/settings/resources", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ profile }),
    });
    showToast(`Resource profile: ${budget.profile} (${budget.active_devices.length} GPU · ${budget.cpu_workers} CPU · nice ${budget.ffmpeg_nice})`);
    refreshStatus();
  } catch (err) {
    showToast(err.message, true);
    refreshStatus();
  }
});

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

// Remember last backup folder across server restarts / refreshes.
function rememberRootDir(val) {
  const clean = (val || "").trim();
  if (!clean) return;
  try { localStorage.setItem("airgapmedia_last_root", clean); } catch (_) {}
  if (!$("triage-root").value) $("triage-root").value = clean;
  if (!$("dup-root").value) $("dup-root").value = clean;
  if (!$("q-root-input").value) $("q-root-input").value = clean;
  if ($("alb-root") && !$("alb-root").value) $("alb-root").value = clean;
}

try {
  const savedRoot = localStorage.getItem("airgapmedia_last_root");
  if (savedRoot) rememberRootDir(savedRoot);
} catch (_) {}

$("triage-root").addEventListener("change", (e) => rememberRootDir(e.target.value));
$("dup-root").addEventListener("change", (e) => rememberRootDir(e.target.value));
$("q-root-input").addEventListener("change", (e) => rememberRootDir(e.target.value));
$("alb-root").addEventListener("change", (e) => rememberRootDir(e.target.value));

// --- TAB 1: BACKUP TRIAGE ---
$("triage-scan-btn").addEventListener("click", async () => {
  const rootDir = $("triage-root").value.trim();
  if (!rootDir) return showToast("Enter a phone backup folder path", true);

  $("triage-scan-btn").disabled = true;
  try {
    const job = await apiJson("/api/triage/scan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ root_dir: rootDir, run_ai_vision: $("triage-ai-vision").checked }),
    });
    const result = await pollJob(job.job_id, (j) => updateProgressUI("triage", j));
    $("triage-progress").classList.add("hidden");
    if (!result) return;
    state.triageData = result;
    state.triageFilter = "all";
    state.triagePage = 1;
    // Start with 0 selected so hidden categories are never quarantined unintentionally.
    state.triageSelected = new Set();
    $("q-root-input").value = result.root_dir;
    renderTriage();
  } catch (err) {
    showToast(err.message, true);
  } finally {
    $("triage-scan-btn").disabled = false;
  }
});

function getFilteredTriageItems() {
  const data = state.triageData;
  if (!data) return [];
  return data.items.filter((it) => {
    if (state.triageFilter === "all") return true;
    if (state.triageFilter.startsWith("cat:")) return it.category === state.triageFilter.slice(4);
    return it.action === state.triageFilter;
  });
}

function recomputeTriageStats() {
  const data = state.triageData;
  if (!data) return;
  const byAction = {};
  const byCat = {};
  let reclaimable = 0;
  let reviewBytes = 0;
  for (const it of data.items) {
    byAction[it.action] = (byAction[it.action] || 0) + 1;
    byCat[it.category] = (byCat[it.category] || 0) + 1;
    if (it.action === "discard") reclaimable += it.size_bytes;
    else if (it.action === "review") reviewBytes += it.size_bytes;
  }
  data.total_files = data.items.length;
  data.counts_by_action = byAction;
  data.counts_by_category = byCat;
  data.reclaimable_bytes = reclaimable;
  data.review_bytes = reviewBytes;
}

function renderPagination(el, page, totalPages, totalCount, pageSize, onPage) {
  if (totalPages <= 1) {
    el.classList.add("hidden");
    el.innerHTML = "";
    return;
  }
  const start = (page - 1) * pageSize + 1;
  const end = Math.min(page * pageSize, totalCount);
  el.classList.remove("hidden");
  el.innerHTML = `
    <span>Showing ${start}&ndash;${end} of ${totalCount}</span>
    <div class="actions-row">
      <button class="btn btn-secondary btn-sm pg-prev" type="button" ${page <= 1 ? "disabled" : ""}>Prev</button>
      <span>Page ${page} / ${totalPages}</span>
      <button class="btn btn-secondary btn-sm pg-next" type="button" ${page >= totalPages ? "disabled" : ""}>Next</button>
    </div>
  `;
  el.querySelector(".pg-prev").addEventListener("click", () => onPage(page - 1));
  el.querySelector(".pg-next").addEventListener("click", () => onPage(page + 1));
}

function renderTriage() {
  const data = state.triageData;
  if (!data) return;
  $("triage-results").classList.remove("hidden");

  const counts = data.counts_by_action || {};
  $("triage-stats").innerHTML = `
    <div class="stat-card"><div class="stat-label">Total Scanned</div><div class="stat-value">${data.total_files}</div></div>
    <div class="stat-card"><div class="stat-label">Safe Discard (${counts.discard || 0})</div><div class="stat-value" style="color:var(--danger)">${formatBytes(data.reclaimable_bytes)}</div></div>
    <div class="stat-card"><div class="stat-label">Review Needed (${counts.review || 0})</div><div class="stat-value" style="color:var(--warn)">${formatBytes(data.review_bytes)}</div></div>
    <div class="stat-card"><div class="stat-label">Keep Protected</div><div class="stat-value" style="color:var(--good)">${counts.keep || 0}</div></div>
  `;

  const filterDefs = [
    ["all", `All (${data.items.length})`],
    ["discard", `Discard (${counts.discard || 0})`],
    ["review", `Review (${counts.review || 0})`],
    ["keep", `Keep (${counts.keep || 0})`],
  ];
  for (const [cat, cnt] of Object.entries(data.counts_by_category || {})) {
    filterDefs.push([`cat:${cat}`, `${cat} (${cnt})`]);
  }
  const filtersEl = $("triage-filters");
  filtersEl.innerHTML = "";
  for (const [key, label] of filterDefs) {
    const btn = document.createElement("button");
    btn.className = `chip ${state.triageFilter === key ? "active" : ""}`;
    btn.textContent = label;
    btn.onclick = () => {
      state.triageFilter = key;
      state.triagePage = 1;
      renderTriage();
    };
    filtersEl.appendChild(btn);
  }

  const filtered = getFilteredTriageItems();
  const totalPages = Math.max(1, Math.ceil(filtered.length / TRIAGE_PAGE_SIZE));
  if (state.triagePage > totalPages) state.triagePage = totalPages;
  const pageStart = (state.triagePage - 1) * TRIAGE_PAGE_SIZE;
  const pageItems = filtered.slice(pageStart, pageStart + TRIAGE_PAGE_SIZE);

  const tbody = $("triage-tbody");
  tbody.innerHTML = "";
  const frag = document.createDocumentFragment();
  for (const it of pageItems) {
    const tr = document.createElement("tr");
    const checked = state.triageSelected.has(it.path) ? "checked" : "";
    const previewHtml = it.is_image && it.category !== "corrupt_media"
      ? `<img class="thumb" src="${imageUrl(it.path, 1)}" loading="lazy" alt="" />`
      : `<div class="file-badge">${esc((it.name.split(".").pop() || "FILE").slice(0, 5).toUpperCase())}</div>`;
    const badgeCls = it.action === "discard" ? "badge-discard" : it.action === "review" ? "badge-review" : "badge-keep";
    const confTxt = it.confidence < 1.0 ? ` (${Math.round(it.confidence * 100)}%)` : "";

    tr.innerHTML = `
      <td><input type="checkbox" class="triage-cb" ${checked} /></td>
      <td class="preview-cell">${previewHtml}</td>
      <td><div>${esc(it.rel_path)}</div><div class="muted" style="font-size:11px">${it.width ? `${it.width}×${it.height}` : ""}</div></td>
      <td><span class="badge badge-neutral">${esc(it.category)}</span></td>
      <td><span class="badge ${badgeCls}">${esc(it.action.toUpperCase())}</span></td>
      <td>${esc(it.reason)}${confTxt}</td>
      <td style="text-align:right;white-space:nowrap">${formatBytes(it.size_bytes)}</td>
    `;
    const cb = tr.querySelector(".triage-cb");
    cb.addEventListener("change", () => {
      if (cb.checked) state.triageSelected.add(it.path);
      else state.triageSelected.delete(it.path);
      updateTriageSelectionCount();
    });
    const img = tr.querySelector("img.thumb");
    if (img) img.addEventListener("click", () => openLightbox(it.path, it.rel_path));
    frag.appendChild(tr);
  }
  tbody.appendChild(frag);

  $("triage-check-all").checked = filtered.length > 0 && filtered.every((it) => state.triageSelected.has(it.path));
  renderPagination($("triage-pagination"), state.triagePage, totalPages, filtered.length, TRIAGE_PAGE_SIZE, (p) => {
    state.triagePage = p;
    renderTriage();
  });
  updateTriageSelectionCount();
}

function updateTriageSelectionCount() {
  const n = state.triageSelected.size;
  $("triage-sel-count").textContent = n;
  $("quarantine-triage-btn").disabled = n === 0;
  const filtered = getFilteredTriageItems();
  const allInView = filtered.length > 0 && filtered.every((it) => state.triageSelected.has(it.path));
  $("select-visible-btn").textContent = allInView ? `Deselect All in View (${filtered.length})` : `Select All in View (${filtered.length})`;
  $("triage-check-all").checked = allInView;
}

function toggleTriageSelectAllInView(forceAll = null) {
  if (!state.triageData) return;
  const filtered = getFilteredTriageItems();
  const allInView = filtered.length > 0 && filtered.every((it) => state.triageSelected.has(it.path));
  const selectAll = forceAll !== null ? forceAll : !allInView;
  for (const it of filtered) {
    if (selectAll) state.triageSelected.add(it.path);
    else state.triageSelected.delete(it.path);
  }
  renderTriage();
}

$("select-visible-btn").addEventListener("click", () => toggleTriageSelectAllInView());
$("select-safe-btn").addEventListener("click", () => {
  if (!state.triageData) return;
  state.triageSelected = new Set(state.triageData.items.filter((i) => i.action === "discard").map((i) => i.path));
  renderTriage();
});
$("clear-triage-sel-btn").addEventListener("click", () => {
  state.triageSelected.clear();
  renderTriage();
});
$("triage-check-all").addEventListener("change", (e) => toggleTriageSelectAllInView(e.target.checked));

$("quarantine-triage-btn").addEventListener("click", async () => {
  if (!state.triageData || state.triageSelected.size === 0) return;
  const paths = [];
  const reasons = {};
  const categories = {};
  const catBreakdown = {};
  let totalBytes = 0;
  for (const it of state.triageData.items) {
    if (state.triageSelected.has(it.path)) {
      paths.push(it.path);
      reasons[it.path] = it.reason;
      categories[it.path] = it.category;
      catBreakdown[it.category] = (catBreakdown[it.category] || 0) + 1;
      totalBytes += it.size_bytes;
    }
  }
  const summaryLines = Object.entries(catBreakdown)
    .map(([cat, cnt]) => `• ${cat}: ${cnt}`)
    .join("\n");
  if (!window.confirm(`Move ${paths.length} selected files (${formatBytes(totalBytes)}) to _quarantine?\n\n${summaryLines}`)) {
    return;
  }
  try {
    const res = await apiJson("/api/quarantine/move", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ root_dir: state.triageData.root_dir, paths, reasons, categories }),
    });
    const movedSet = new Set(res.moved.map((m) => m.original_path));
    state.triageData.items = state.triageData.items.filter((it) => !movedSet.has(it.path));
    for (const p of movedSet) state.triageSelected.delete(p);
    recomputeTriageStats();
    renderTriage();
    showToast(`Moved ${res.moved_count} files (${formatBytes(res.total_bytes)}) to _quarantine`);
  } catch (err) {
    showToast(err.message, true);
  }
});

// --- TAB 2: DUPLICATE IMAGE PICKER ---
$("dup-threshold").addEventListener("input", (e) => {
  $("dup-threshold-val").textContent = Number(e.target.value).toFixed(2);
});

$("dup-scan-btn").addEventListener("click", async () => {
  const rootDir = $("dup-root").value.trim();
  if (!rootDir) return showToast("Enter a photo folder path", true);

  $("dup-scan-btn").disabled = true;
  try {
    const job = await apiJson("/api/duplicates/scan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ root_dir: rootDir, threshold: Number($("dup-threshold").value) }),
    });
    const result = await pollJob(job.job_id, (j) => updateProgressUI("dup", j));
    $("dup-progress").classList.add("hidden");
    if (!result) return;
    loadDuplicateResult(result);
    $("dup-recluster-btn").disabled = false;
    $("q-root-input").value = result.root_dir;
  } catch (err) {
    showToast(err.message, true);
  } finally {
    $("dup-scan-btn").disabled = false;
  }
});

$("dup-recluster-btn").addEventListener("click", async () => {
  if (!state.dupData) return;
  const btn = $("dup-recluster-btn");
  btn.disabled = true;
  btn.textContent = "Re-clustering...";
  try {
    const result = await apiJson("/api/duplicates/recluster", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ root_dir: state.dupData.root_dir, threshold: Number($("dup-threshold").value) }),
    });
    loadDuplicateResult(result);
  } catch (err) {
    showToast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Re-cluster";
  }
});

function loadDuplicateResult(result) {
  state.dupData = result;
  state.dupPage = 1;
  state.dupFilter = "all";
  state.dupDecisions.clear();
  // Nothing is discarded until the user accepts a group (status: pending | accepted | keep_all | custom).
  state.dupGroupStatus = new Map(result.clusters.map((g) => [g.cluster_id, "pending"]));
  renderDuplicates();
}

function dupGroupStatus(grp) {
  return state.dupGroupStatus.get(grp.cluster_id) || "pending";
}

function setGroupStatus(grp, status) {
  state.dupGroupStatus.set(grp.cluster_id, status);
  for (const it of grp.items) {
    const keep = status === "keep_all" || status === "pending" || it.recommended_keep;
    state.dupDecisions.set(it.path, keep ? "keep" : "discard");
  }
}

function itemDecision(grp, it) {
  if (dupGroupStatus(grp) === "pending") return it.recommended_keep ? "suggest_keep" : "suggest_discard";
  return state.dupDecisions.get(it.path) || "keep";
}

function getFilteredDupGroups() {
  const data = state.dupData;
  if (!data) return [];
  return data.clusters.filter((g) => {
    switch (state.dupFilter) {
      case "exact": return g.is_exact_group;
      case "near": return !g.is_exact_group;
      case "pending": return dupGroupStatus(g) === "pending";
      case "decided": return dupGroupStatus(g) !== "pending";
      default: return true;
    }
  });
}

function currentDupPageGroups() {
  const filtered = getFilteredDupGroups();
  const start = (state.dupPage - 1) * DUP_PAGE_SIZE;
  return filtered.slice(start, start + DUP_PAGE_SIZE);
}

function renderDupToolbar() {
  const data = state.dupData;
  let pending = 0;
  let decided = 0;
  let exactPending = 0;
  for (const g of data.clusters) {
    if (dupGroupStatus(g) === "pending") {
      pending++;
      if (g.is_exact_group) exactPending++;
    } else {
      decided++;
    }
  }
  const exactTotal = data.clusters.filter((g) => g.is_exact_group).length;
  $("dup-summary").innerHTML = `
    <span><strong>${data.total_images}</strong> photos scanned</span>
    <span><strong>${data.cluster_count}</strong> groups (<strong>${exactTotal}</strong> exact copies, <strong>${data.cluster_count - exactTotal}</strong> look-alikes)</span>
    <span>Reviewed: <strong>${decided}</strong> / ${data.cluster_count}</span>
  `;

  const chips = [
    ["all", `All (${data.cluster_count})`],
    ["pending", `Needs review (${pending})`],
    ["decided", `Decided (${decided})`],
    ["exact", `Exact copies (${exactTotal})`],
    ["near", `Look-alikes (${data.cluster_count - exactTotal})`],
  ];
  const el = $("dup-filters");
  el.innerHTML = "";
  for (const [key, label] of chips) {
    const b = document.createElement("button");
    b.className = `chip ${state.dupFilter === key ? "active" : ""}`;
    b.textContent = label;
    b.onclick = () => {
      state.dupFilter = key;
      state.dupPage = 1;
      renderDuplicates();
    };
    el.appendChild(b);
  }
  $("dup-accept-exact-btn").textContent = `Accept AI picks for exact copies (${exactPending})`;
  $("dup-accept-exact-btn").disabled = exactPending === 0;
  const pagePending = currentDupPageGroups().filter((g) => dupGroupStatus(g) === "pending").length;
  $("dup-accept-page-btn").textContent = `Accept AI picks on this page (${pagePending})`;
  $("dup-accept-page-btn").disabled = pagePending === 0;
  $("dup-reset-btn").disabled = decided === 0;
}

function renderDuplicates() {
  const data = state.dupData;
  if (!data) return;
  $("dup-results").classList.remove("hidden");
  renderDupToolbar();

  const container = $("dup-groups");
  container.innerHTML = "";
  const filtered = getFilteredDupGroups();
  if (filtered.length === 0) {
    container.innerHTML = `<div class="card muted">No groups in this view${data.clusters.length === 0 ? ` (threshold ${data.threshold})` : ""}.</div>`;
    $("dup-pagination").classList.add("hidden");
    updateDupDiscardCount();
    return;
  }

  const totalPages = Math.max(1, Math.ceil(filtered.length / DUP_PAGE_SIZE));
  if (state.dupPage > totalPages) state.dupPage = totalPages;
  const frag = document.createDocumentFragment();
  for (const grp of currentDupPageGroups()) {
    frag.appendChild(renderDupGroupCard(grp));
  }
  container.appendChild(frag);
  renderPagination($("dup-pagination"), state.dupPage, totalPages, filtered.length, DUP_PAGE_SIZE, (p) => {
    state.dupPage = p;
    renderDuplicates();
    $("dup-results").scrollIntoView({ behavior: "smooth" });
  });
  updateDupDiscardCount();
}

function renderDupGroupCard(grp) {
  const status = dupGroupStatus(grp);
  const statusBadge = {
    pending: `<span class="badge badge-review">Needs review</span>`,
    accepted: `<span class="badge badge-keep">AI pick accepted</span>`,
    keep_all: `<span class="badge badge-neutral">Keeping all</span>`,
    custom: `<span class="badge badge-keep">Custom choice</span>`,
  }[status];
  const kindBadge = grp.is_exact_group
    ? `<span class="badge badge-neutral">Exact copies</span>`
    : `<span class="badge badge-neutral">Look-alike ${(grp.avg_similarity * 100).toFixed(1)}%</span>`;

  const card = document.createElement("div");
  card.className = `group-card group-${status}`;
  card.innerHTML = `
    <div class="group-header">
      <div class="actions-row"><strong>${grp.count} photos</strong>${kindBadge}${statusBadge}</div>
      <div class="actions-row">
        <button class="btn btn-primary btn-sm g-accept" type="button" ${status === "accepted" ? "disabled" : ""}>Accept AI pick</button>
        <button class="btn btn-secondary btn-sm g-keepall" type="button" ${status === "keep_all" ? "disabled" : ""}>Keep all</button>
        ${status !== "pending" ? `<button class="btn btn-ghost btn-sm g-undo" type="button">Undo</button>` : ""}
      </div>
    </div>
    <div class="group-grid"></div>
  `;
  card.querySelector(".g-accept").onclick = () => { setGroupStatus(grp, "accepted"); rerenderGroup(card, grp); };
  card.querySelector(".g-keepall").onclick = () => { setGroupStatus(grp, "keep_all"); rerenderGroup(card, grp); };
  const undo = card.querySelector(".g-undo");
  if (undo) undo.onclick = () => { setGroupStatus(grp, "pending"); rerenderGroup(card, grp); };

  const grid = card.querySelector(".group-grid");
  for (const it of grp.items) {
    const d = itemDecision(grp, it);
    const cls = { keep: "is-keep", discard: "is-discard", suggest_keep: "is-suggest-keep", suggest_discard: "is-suggest-discard" }[d];
    const btnLabel = {
      keep: "Keeping (click to discard)",
      discard: "Discarding (click to keep)",
      suggest_keep: "Suggested: keep",
      suggest_discard: "Suggested: discard (click to discard now)",
    }[d];
    const btnCls = d === "discard" ? "btn-danger" : "btn-secondary";
    const pCard = document.createElement("div");
    pCard.className = `photo-card ${cls}`;
    pCard.innerHTML = `
      <div class="photo-img-wrap">
        <img src="${imageUrl(it.path, 1)}" loading="lazy" alt="${esc(it.name)}" />
        ${it.recommended_keep ? `<span class="best-pill">&starf; AI Best Pick</span>` : ""}
      </div>
      <div class="photo-body">
        <div class="photo-title">${esc(it.rel_path)}</div>
        ${it.pick_reason ? `<div style="font-size:11px;color:var(--good)">${esc(it.pick_reason)}</div>` : ""}
        <div class="metrics-grid">
          <span>Score: <strong>${it.composite_score}</strong></span>
          <span>Sim: ${it.is_exact_match ? "Exact" : `${(it.similarity * 100).toFixed(1)}%`}</span>
          <span>MUSIQ: ${it.musiq_tech}</span>
          <span>AVA: ${it.musiq_ava}</span>
          <span>Sharp: ${it.sharpness}</span>
          <span>${it.width}&times;${it.height}</span>
          <span>Size: ${formatBytes(it.size_bytes)}</span>
        </div>
        <button class="btn btn-sm toggle-keep-btn ${btnCls}" type="button">${btnLabel}</button>
      </div>
    `;
    pCard.querySelector("img").addEventListener("click", () => openLightbox(it.path, `${it.rel_path} (${it.width}×${it.height})`));
    pCard.querySelector(".toggle-keep-btn").addEventListener("click", () => {
      if (dupGroupStatus(grp) === "pending") {
        // First manual click on a pending group: start from keep-all, then flip this photo.
        setGroupStatus(grp, "keep_all");
      }
      const next = state.dupDecisions.get(it.path) === "keep" ? "discard" : "keep";
      state.dupDecisions.set(it.path, next);
      state.dupGroupStatus.set(grp.cluster_id, "custom");
      rerenderGroup(card, grp);
    });
    grid.appendChild(pCard);
  }
  return card;
}

function rerenderGroup(card, grp) {
  card.replaceWith(renderDupGroupCard(grp));
  renderDupToolbar();
  updateDupDiscardCount();
}

function updateDupDiscardCount() {
  let count = 0;
  let bytes = 0;
  if (state.dupData) {
    for (const g of state.dupData.clusters) {
      if (dupGroupStatus(g) === "pending") continue;
      for (const it of g.items) {
        if (state.dupDecisions.get(it.path) === "discard") {
          count++;
          bytes += it.size_bytes;
        }
      }
    }
  }
  $("dup-discard-count").textContent = count;
  $("dup-discard-bytes").textContent = formatBytes(bytes);
  $("quarantine-dups-btn").disabled = count === 0;
}

$("dup-accept-exact-btn").addEventListener("click", () => {
  if (!state.dupData) return;
  for (const g of state.dupData.clusters) {
    if (g.is_exact_group && dupGroupStatus(g) === "pending") setGroupStatus(g, "accepted");
  }
  renderDuplicates();
});
$("dup-accept-page-btn").addEventListener("click", () => {
  for (const g of currentDupPageGroups()) {
    if (dupGroupStatus(g) === "pending") setGroupStatus(g, "accepted");
  }
  renderDuplicates();
});
$("dup-reset-btn").addEventListener("click", () => {
  if (!state.dupData || !window.confirm("Reset all duplicate decisions back to 'Needs review'?")) return;
  for (const g of state.dupData.clusters) setGroupStatus(g, "pending");
  renderDuplicates();
});

$("quarantine-dups-btn").addEventListener("click", async () => {
  if (!state.dupData) return;
  const paths = [];
  const reasons = {};
  const categories = {};
  let allDiscardGroups = 0;
  for (const grp of state.dupData.clusters) {
    if (dupGroupStatus(grp) === "pending") continue;
    const kept = grp.items.find((it) => state.dupDecisions.get(it.path) === "keep");
    if (!kept) allDiscardGroups++;
    for (const it of grp.items) {
      if (state.dupDecisions.get(it.path) === "discard") {
        paths.push(it.path);
        reasons[it.path] = kept ? `Duplicate of kept photo (${kept.name})` : "Duplicate selected for discard";
        categories[it.path] = grp.is_exact_group ? "exact_duplicate_photo" : "duplicate_photo";
      }
    }
  }
  if (!paths.length) return;
  const warn = allDiscardGroups ? `\n\nWARNING: ${allDiscardGroups} group(s) have NO photo kept.` : "";
  if (!window.confirm(`Move ${paths.length} discarded photos from reviewed groups to _quarantine?${warn}`)) return;
  try {
    const res = await apiJson("/api/quarantine/move", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ root_dir: state.dupData.root_dir, paths, reasons, categories }),
    });
    const movedSet = new Set(res.moved.map((m) => m.original_path));
    for (const p of movedSet) state.dupDecisions.delete(p);
    state.dupData.clusters = state.dupData.clusters
      .map((g) => {
        const items = g.items.filter((it) => !movedSet.has(it.path));
        return { ...g, items, count: items.length };
      })
      .filter((g) => g.items.length >= 2);
    state.dupData.cluster_count = state.dupData.clusters.length;
    renderDuplicates();
    showToast(`Moved ${res.moved_count} duplicate photos (${formatBytes(res.total_bytes)}) to _quarantine`);
  } catch (err) {
    showToast(err.message, true);
  }
});

// --- TAB 3: 4K UPSCALER & DEBLUR ---
const VIDEO_EXT_RE = /\.(mp4|mov|m4v|mkv|avi|webm|3gp)$/i;

function defaultUploadPrompt() {
  const task = $("up-task").value;
  if (task === "auto_4k") return "Drop or select a photo or video (JPG, PNG, HEIC, MP4, MOV...)";
  if (task === "video_4k") return "Drop or select a video (MP4, MOV, M4V, MKV, AVI, WebM, 3GP)";
  return "Drop or select an image (JPG, PNG, WebP, HEIC)";
}

function syncUpscalerControls() {
  const task = $("up-task").value;
  const isAuto = task === "auto_4k";
  const isVideo = task === "video_4k";
  const isDeblur = task === "image_deblur";
  const showImageOpts = !isVideo;
  const showVideoOpts = isAuto || isVideo;

  $("up-upload-box").classList.toggle("hidden", state.upscaleMode !== "upload");
  $("up-path-box").classList.toggle("hidden", state.upscaleMode === "upload");
  $("up-target-mode-field").classList.toggle("hidden", isDeblur);
  $("up-enhance-4k-field").classList.toggle("hidden", isDeblur);
  $("up-format-field").classList.toggle("hidden", !showImageOpts);
  $("up-blur-correction-field").classList.toggle("hidden", !showImageOpts);
  $("up-restore-faces-field").classList.toggle("hidden", !showImageOpts);
  $("up-video-preset-field").classList.toggle("hidden", !showVideoOpts);
  $("up-video-codec-field").classList.toggle("hidden", !showVideoOpts);
  $("up-video-stabilize-field").classList.toggle("hidden", !showVideoOpts);
  $("up-video-night-field").classList.toggle("hidden", !showVideoOpts);
  $("up-run-btn").textContent = isDeblur
    ? "Fix Blurry Image"
    : isVideo
      ? "Upscale Video to 4K"
      : isAuto
        ? "Auto Upscale to 4K"
        : "Upscale to 4K";

  const fileInput = $("up-file-input");
  const wantAccept = isAuto
    ? "image/*,video/*,.heic,.heif,.mp4,.mov,.m4v,.mkv,.avi,.webm,.3gp"
    : isVideo
      ? "video/*,.mp4,.mov,.m4v,.mkv,.avi,.webm,.3gp"
      : "image/*,.heic,.heif";
  if (fileInput.accept !== wantAccept) {
    fileInput.accept = wantAccept;
    fileInput.value = "";
    $("up-file-label").textContent = defaultUploadPrompt();
  }

  if (state.upscaleMode === "batch_folder") {
    const outSub = isDeblur ? "_deblurred" : "_upscaled_4k";
    $("up-path-label").textContent = isAuto
      ? `Media Folder Path (auto-detects photos & videos into <folder>/${outSub}/)`
      : isVideo
        ? `Video Folder Path (outputs MP4s into <folder>/${outSub}/)`
        : `Folder Path (outputs into <folder>/${outSub}/)`;
    $("up-path-input").placeholder = isAuto ? "/path/to/media_folder" : isVideo ? "/path/to/videos" : "/path/to/photos";
  } else if (isAuto) {
    $("up-path-label").textContent = "Photo or Video File Path";
    $("up-path-input").placeholder = "/path/to/photo_or_video";
  } else if (isVideo) {
    $("up-path-label").textContent = "Video File Path (outputs MP4 into <folder>/_upscaled_4k/)";
    $("up-path-input").placeholder = "/path/to/old_video.mp4";
  } else {
    $("up-path-label").textContent = "Image File Path";
    $("up-path-input").placeholder = "/path/to/photo.jpg";
  }
}

document.querySelectorAll(".mode-pill").forEach((pill) => {
  pill.addEventListener("click", () => {
    document.querySelectorAll(".mode-pill").forEach((p) => p.classList.remove("active"));
    pill.classList.add("active");
    state.upscaleMode = pill.dataset.mode;
    syncUpscalerControls();
  });
});
$("up-task").addEventListener("change", syncUpscalerControls);

$("up-file-input").addEventListener("change", (e) => {
  const f = e.target.files?.[0];
  $("up-file-label").textContent = f ? `Selected: ${f.name} (${formatBytes(f.size)})` : defaultUploadPrompt();
});

$("up-run-btn").addEventListener("click", async () => {
  const task = $("up-task").value;
  const isAuto = task === "auto_4k";
  const isVideo = task === "video_4k";
  const isDeblur = task === "image_deblur";
  const variant = isDeblur ? "deblur" : "quality";
  const mode = isDeblur ? "1x" : $("up-target-mode").value;
  const outputFormat = $("up-format").value;
  const enhance = isDeblur ? true : $("up-enhance-4k").checked;
  const blurCorrection = isVideo ? "off" : $("up-blur-correction").value;
  const restoreFaces = !isVideo && $("up-restore-faces").checked;
  const preset = $("up-video-preset").value;
  const codec = $("up-video-codec").value;
  const stabilize = $("up-video-stabilize").checked;
  const nightDenoise = $("up-video-night").checked;

  $("up-run-btn").disabled = true;
  $("up-single-result").classList.add("hidden");
  $("up-batch-result").classList.add("hidden");
  $("up-video-result").classList.add("hidden");

  try {
    if (state.upscaleMode === "upload") {
      const file = $("up-file-input").files?.[0];
      if (!file) throw new Error("Choose a file to upload");
      const uploadAsVideo = isVideo || (isAuto && (file.type.startsWith("video/") || VIDEO_EXT_RE.test(file.name)));
      if (uploadAsVideo) {
        const form = new FormData();
        form.append("file", file);
        form.append("preset", preset);
        form.append("mode", mode);
        form.append("codec", codec);
        form.append("enhance_existing_4k", String(enhance));
        form.append("stabilize", String(stabilize));
        form.append("night_denoise", String(nightDenoise));
        updateProgressUI("up", { stage: "Uploading video...", current: 0, total: 1 });
        const data = await apiJson("/api/upscale/video/upload", { method: "POST", body: form });
        const res = await pollJob(data.job_id, (j) => updateProgressUI("up", j));
        $("up-progress").classList.add("hidden");
        if (res) showVideoUpscale(res);
      } else {
        const form = new FormData();
        form.append("file", file);
        form.append("mode", mode);
        form.append("output_format", outputFormat);
        form.append("enhance_existing_4k", String(enhance));
        form.append("variant", variant);
        form.append("blur_correction", blurCorrection);
        form.append("restore_faces", String(restoreFaces));
        const stageMsg = isDeblur
          ? "Restoring blurry photo (NAFNet / Diffusion Rescue) on GPU..."
          : blurCorrection !== "off" || restoreFaces
            ? "Restoring & upscaling to 4K on GPU..."
            : "Upscaling with RealESRGAN_x4plus on GPU...";
        updateProgressUI("up", { stage: stageMsg, current: 0, total: 1 });
        const data = await apiJson("/api/upscale/upload", { method: "POST", body: form });
        $("up-progress").classList.add("hidden");
        showSingleUpscale(data.result);
      }
    } else if (isAuto) {
      const targetPath = $("up-path-input").value.trim();
      if (!targetPath) throw new Error("Enter a photo, video, or folder path");
      const data = await apiJson("/api/upscale/auto", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          path: targetPath,
          mode,
          output_format: outputFormat,
          enhance_existing_4k: enhance,
          blur_correction: blurCorrection,
          restore_faces: restoreFaces,
          preset,
          codec,
          stabilize,
          night_denoise: nightDenoise,
        }),
      });
      if (data.mode === "mixed_batch") {
        const res = await pollJob(data.job_id, (j) => updateProgressUI("up", j));
        $("up-progress").classList.add("hidden");
        if (res) showBatchUpscale(res, false);
      } else if (data.mode === "video") {
        const res = await pollJob(data.job_id, (j) => updateProgressUI("up", j));
        $("up-progress").classList.add("hidden");
        if (res) showVideoUpscale(res);
      } else {
        $("up-progress").classList.add("hidden");
        showSingleUpscale(data.result);
      }
    } else if (isVideo) {
      const targetPath = $("up-path-input").value.trim();
      if (!targetPath) throw new Error("Enter a video file or folder path");
      const data = await apiJson("/api/upscale/video", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          path: targetPath,
          preset,
          mode,
          codec,
          enhance_existing_4k: enhance,
          stabilize,
          night_denoise: nightDenoise,
        }),
      });
      const res = await pollJob(data.job_id, (j) => updateProgressUI("up", j));
      $("up-progress").classList.add("hidden");
      if (res) {
        if (data.mode === "video_batch") showBatchUpscale(res, true);
        else showVideoUpscale(res);
      }
    } else {
      const targetPath = $("up-path-input").value.trim();
      if (!targetPath) throw new Error("Enter a file or folder path");
      const data = await apiJson("/api/upscale/path", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          path: targetPath,
          mode,
          output_format: outputFormat,
          enhance_existing_4k: enhance,
          variant,
          blur_correction: blurCorrection,
          restore_faces: restoreFaces,
        }),
      });
      if (data.mode === "batch") {
        const res = await pollJob(data.job_id, (j) => updateProgressUI("up", j));
        $("up-progress").classList.add("hidden");
        if (res) showBatchUpscale(res, false);
      } else {
        $("up-progress").classList.add("hidden");
        showSingleUpscale(data.result);
      }
    }
  } catch (err) {
    $("up-progress").classList.add("hidden");
    showToast(err.message, true);
  } finally {
    $("up-run-btn").disabled = false;
  }
});

function showVideoUpscale(res) {
  if (res.skipped) {
    showToast(res.reason);
    return;
  }
  $("up-video-result").classList.remove("hidden");
  $("up-video-meta").innerHTML = `
    <span>${res.input_width}&times;${res.input_height} &rarr; <strong>${res.output_width}&times;${res.output_height}</strong></span>
    <span>Preset: <strong>${esc(res.preset)}</strong></span>
    <span>Frames: <strong>${res.frames_processed}</strong> (${res.fps} fps)</span>
    <span>Size: <strong>${formatBytes(res.output_bytes)}</strong></span>
    <span>Time: <strong>${res.elapsed_sec}s</strong></span>
  `;
  $("up-video-download-link").href = `/api/download?path=${encodeURIComponent(res.output_path)}`;
  $("up-video-path").textContent = `Saved to: ${res.output_path}`;
}

function showSingleUpscale(res) {
  if (res.skipped) {
    showToast(res.reason);
    return;
  }
  const isDeblur = res.variant === "deblur";
  $("up-single-result").classList.remove("hidden");
  const sharpHtml = res.sharpness_before !== undefined
    ? `<span>Sharpness: ${res.sharpness_before} &rarr; <strong>${res.sharpness_after}</strong></span>`
    : "";
  const blurActionLabel = res.blur_action === "diffusion"
    ? "Diffusion Rescue (Step 2)"
    : res.blur_action === "nafnet"
      ? "NAFNet Motion Deblur (Step 1)"
      : "";
  const deblurHtml = blurActionLabel ? `<span>Blur Fix: <strong>${blurActionLabel}</strong></span>` : "";
  const faceHtml = res.faces_restored ? `<span>Faces Restored: <strong>${res.faces_restored}</strong></span>` : "";
  $("up-single-meta").innerHTML = `
    <span>${res.input_width}&times;${res.input_height} &rarr; <strong>${res.output_width}&times;${res.output_height}</strong></span>
    ${sharpHtml}
    ${deblurHtml}
    ${faceHtml}
    <span>Size: <strong>${formatBytes(res.output_bytes)}</strong></span>
    <span>Time: <strong>${res.elapsed_sec}s</strong></span>
  `;
  $("up-download-link").textContent = isDeblur ? "Download Deblurred Image" : "Download 4K Image";
  $("up-download-link").href = `/api/download?path=${encodeURIComponent(res.output_path)}`;
  $("compare-after-label").textContent = isDeblur ? "Deblurred" : "4K Upscaled";
  $("compare-before").src = imageUrl(res.input_path, 0);
  $("compare-after").src = imageUrl(res.output_path, 0);
  setCompareSplit(50);
}

function showBatchUpscale(res, isVideo = false) {
  state.batchData = res;
  state.batchIsVideo = isVideo;
  state.batchPage = 1;
  renderBatchUpscale();
}

function renderBatchUpscale() {
  const res = state.batchData;
  if (!res) return;
  const isVideo = state.batchIsVideo;
  $("up-batch-result").classList.remove("hidden");
  const deblurStat = res.deblurred_count ? `<span>Deblurred: <strong>${res.deblurred_count}</strong></span>` : "";
  const diffStat = res.diffusion_count ? `<span>Diffusion Rescue: <strong>${res.diffusion_count}</strong></span>` : "";
  const faceStat = res.faces_restored_total ? `<span>Faces Restored: <strong>${res.faces_restored_total}</strong></span>` : "";
  $("up-batch-meta").innerHTML = `
    <span>Processed: <strong>${res.upscaled_count}</strong></span>
    ${deblurStat}
    ${diffStat}
    ${faceStat}
    <span>Skipped (&ge;4K): <strong>${res.skipped_count}</strong></span>
    <span>Errors: <strong>${res.error_count}</strong></span>
    <span>Output: <code>${esc(res.output_dir)}</code></span>
  `;

  const allRows = res.results || [];
  const totalPages = Math.max(1, Math.ceil(allRows.length / TRIAGE_PAGE_SIZE));
  if (state.batchPage > totalPages) state.batchPage = totalPages;
  const start = (state.batchPage - 1) * TRIAGE_PAGE_SIZE;
  const pageRows = allRows.slice(start, start + TRIAGE_PAGE_SIZE);

  const tbody = $("up-batch-tbody");
  tbody.innerHTML = "";
  const frag = document.createDocumentFragment();
  for (const r of pageRows) {
    const tr = document.createElement("tr");
    const rowIsVideo = r.media_type ? r.media_type === "video" : isVideo;
    const previewSrc = r.output_path || r.input_path;
    const name = r.input_path.split(/[\\/]/).pop();
    const previewCell = rowIsVideo
      ? `<div class="file-badge">${esc((name.split(".").pop() || "VID").slice(0, 5).toUpperCase())}</div>`
      : `<img class="thumb" src="${imageUrl(previewSrc, 1)}" loading="lazy" alt="" />`;
    const actionCell = !r.output_path
      ? "-"
      : rowIsVideo
        ? `<a class="btn btn-secondary btn-sm" href="/api/download?path=${encodeURIComponent(r.output_path)}" download>Download</a>`
        : `<button class="btn btn-secondary btn-sm batch-compare-btn" type="button">Compare</button>`;

    tr.innerHTML = `
      <td>${previewCell}</td>
      <td>${esc(name)}</td>
      <td>${r.input_width}&times;${r.input_height}</td>
      <td>${r.skipped ? `<span class="muted">${esc(r.reason)}</span>` : `${r.output_width}&times;${r.output_height}`}</td>
      <td>${r.elapsed_sec}s</td>
      <td>${actionCell}</td>
    `;
    const thumb = tr.querySelector("img.thumb");
    if (thumb) thumb.addEventListener("click", () => openLightbox(previewSrc, name));
    const cmpBtn = tr.querySelector(".batch-compare-btn");
    if (cmpBtn) {
      cmpBtn.addEventListener("click", () => {
        showSingleUpscale(r);
        $("up-single-result").scrollIntoView({ behavior: "smooth" });
      });
    }
    frag.appendChild(tr);
  }
  tbody.appendChild(frag);
  renderPagination($("up-batch-pagination"), state.batchPage, totalPages, allRows.length, TRIAGE_PAGE_SIZE, (p) => {
    state.batchPage = p;
    renderBatchUpscale();
  });
}

// Interactive Before/After split slider
function setCompareSplit(pct) {
  const clamped = Math.max(0, Math.min(100, pct));
  $("compare-before-wrap").style.clipPath = `inset(0 ${100 - clamped}% 0 0)`;
  $("compare-divider").style.left = `${clamped}%`;
}

let draggingCompare = false;
$("compare-container").addEventListener("pointerdown", (e) => {
  draggingCompare = true;
  const rect = $("compare-container").getBoundingClientRect();
  setCompareSplit(((e.clientX - rect.left) / rect.width) * 100);
});
window.addEventListener("pointermove", (e) => {
  if (!draggingCompare) return;
  const rect = $("compare-container").getBoundingClientRect();
  setCompareSplit(((e.clientX - rect.left) / rect.width) * 100);
});
window.addEventListener("pointerup", () => {
  draggingCompare = false;
});

// --- QUARANTINE MODAL ---
$("open-quarantine-btn").addEventListener("click", () => {
  $("quarantine-modal").classList.remove("hidden");
  if ($("q-root-input").value.trim()) loadQuarantine(true);
});
$("close-quarantine-btn").addEventListener("click", () => $("quarantine-modal").classList.add("hidden"));
$("q-refresh-btn").addEventListener("click", () => loadQuarantine(true));

async function loadQuarantine(resetPage = true) {
  const rootDir = $("q-root-input").value.trim();
  if (!rootDir) return showToast("Enter backup root folder", true);
  rememberRootDir(rootDir);
  if (resetPage) {
    state.quarantinePage = 1;
    state.quarantineSelected.clear();
    state.quarantineAllMode = false;
  }
  $("q-summary").textContent = "Loading _quarantine...";
  try {
    const params = new URLSearchParams({
      root_dir: rootDir,
      page: String(state.quarantinePage),
      page_size: String(TRIAGE_PAGE_SIZE),
    });
    if (state.quarantineCategory && state.quarantineCategory !== "all") {
      params.set("category", state.quarantineCategory);
    }
    const data = await apiJson(`/api/quarantine/list?${params.toString()}`);
    state.quarantineItems = data.items || [];
    state.quarantineTotal = data.total_count ?? data.count ?? 0;
    state.quarantineFilteredCount = data.count ?? 0;
    state.quarantineCountsByCat = data.counts_by_category || {};
    $("q-summary").textContent = `${state.quarantineFilteredCount} items in view (${state.quarantineTotal} total in _quarantine, ${formatBytes(data.total_bytes)})`;
    renderQuarantineTable();
  } catch (err) {
    $("q-summary").textContent = `Error: ${err.message}`;
    showToast(err.message, true);
  }
}

function renderQuarantineTable() {
  const filtersEl = $("q-filters");
  filtersEl.innerHTML = "";
  const defs = [["all", `All (${state.quarantineTotal})`]];
  for (const [cat, cnt] of Object.entries(state.quarantineCountsByCat)) {
    defs.push([cat, `${cat} (${cnt})`]);
  }
  for (const [key, label] of defs) {
    const btn = document.createElement("button");
    btn.className = `chip ${state.quarantineCategory === key ? "active" : ""}`;
    btn.textContent = label;
    btn.onclick = () => {
      state.quarantineCategory = key;
      loadQuarantine(true);
    };
    filtersEl.appendChild(btn);
  }

  const pageItems = state.quarantineItems;
  const totalPages = Math.max(1, Math.ceil(state.quarantineFilteredCount / TRIAGE_PAGE_SIZE));

  const tbody = $("q-tbody");
  tbody.innerHTML = "";
  const frag = document.createDocumentFragment();
  for (const item of pageItems) {
    const tr = document.createElement("tr");
    const checked = state.quarantineAllMode || state.quarantineSelected.has(item.id) ? "checked" : "";
    tr.innerHTML = `
      <td><input type="checkbox" class="q-cb" ${checked} /></td>
      <td>${esc(item.rel_path)}</td>
      <td><span class="badge badge-neutral">${esc(item.category)}</span></td>
      <td>${esc(item.reason)}</td>
      <td style="text-align:right">${formatBytes(item.size_bytes)}</td>
    `;
    const cb = tr.querySelector(".q-cb");
    cb.addEventListener("change", () => {
      if (state.quarantineAllMode && !cb.checked) {
        // Leaving "all" mode: keep the rest of this page selected, drop this row.
        state.quarantineAllMode = false;
        state.quarantineSelected = new Set(state.quarantineItems.map((i) => i.id));
        state.quarantineSelected.delete(item.id);
        renderQuarantineTable();
        return;
      }
      if (cb.checked) state.quarantineSelected.add(item.id);
      else state.quarantineSelected.delete(item.id);
      updateQuarantineButtons();
    });
    frag.appendChild(tr);
  }
  tbody.appendChild(frag);
  renderPagination($("q-pagination"), state.quarantinePage, totalPages, state.quarantineFilteredCount, TRIAGE_PAGE_SIZE, (p) => {
    state.quarantinePage = p;
    loadQuarantine(false);
  });
  updateQuarantineButtons();
}

function quarantineSelectionCount() {
  return state.quarantineAllMode ? state.quarantineFilteredCount : state.quarantineSelected.size;
}

function quarantineViewLabel() {
  const n = state.quarantineFilteredCount;
  return state.quarantineCategory === "all" ? `ALL ${n} quarantined files` : `all ${n} "${state.quarantineCategory}" files`;
}

function quarantineSelectionPayload(rootDir) {
  if (state.quarantineAllMode) {
    if (state.quarantineCategory === "all") return { root_dir: rootDir, restore_all: true };
    return { root_dir: rootDir, category: state.quarantineCategory };
  }
  return { root_dir: rootDir, entry_ids: Array.from(state.quarantineSelected) };
}

function updateQuarantineButtons() {
  const viewCount = state.quarantineFilteredCount;
  const n = quarantineSelectionCount();
  $("q-select-all-btn").disabled = viewCount === 0;
  $("q-select-all-btn").textContent = state.quarantineAllMode ? `Deselect All (${viewCount})` : `Select All (${viewCount})`;
  $("q-check-all").checked = state.quarantineAllMode;
  $("q-restore-btn").disabled = n === 0;
  $("q-restore-btn").textContent = `Restore Selected (${n})`;
  $("q-purge-btn").disabled = n === 0;
  $("q-purge-btn").textContent = `Purge Selected (${n})`;
}

function toggleQuarantineSelectAll(forceAll = null) {
  const selectAll = forceAll !== null ? forceAll : !state.quarantineAllMode;
  state.quarantineAllMode = selectAll;
  state.quarantineSelected.clear();
  renderQuarantineTable();
}

$("q-select-all-btn").addEventListener("click", () => toggleQuarantineSelectAll());
$("q-check-all").addEventListener("change", (e) => toggleQuarantineSelectAll(e.target.checked));

$("q-restore-btn").addEventListener("click", async () => {
  const rootDir = $("q-root-input").value.trim();
  const n = quarantineSelectionCount();
  if (!rootDir || n === 0) return;
  const label = state.quarantineAllMode ? quarantineViewLabel() : `${n} selected files`;
  if (!window.confirm(`Restore ${label} back to their original paths?`)) return;
  try {
    const res = await apiJson("/api/quarantine/restore", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(quarantineSelectionPayload(rootDir)),
    });
    showToast(`Restored ${res.restored_count} files`);
    if (state.quarantineAllMode) state.quarantineCategory = "all";
    await loadQuarantine(true);
  } catch (err) {
    showToast(err.message, true);
  }
});

$("q-purge-btn").addEventListener("click", async () => {
  const rootDir = $("q-root-input").value.trim();
  const n = quarantineSelectionCount();
  if (!rootDir || n === 0) return;
  const label = state.quarantineAllMode ? quarantineViewLabel() : `${n} selected files`;
  if (!window.confirm(`Permanently delete ${label}? This cannot be undone.`)) return;
  try {
    const payload = quarantineSelectionPayload(rootDir);
    delete payload.restore_all; // purge with no ids/category = purge all
    payload.confirm = true;
    const res = await apiJson("/api/quarantine/purge", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    showToast(`Permanently purged ${res.purged_count} files (${formatBytes(res.purged_bytes)})`);
    if (state.quarantineAllMode) state.quarantineCategory = "all";
    await loadQuarantine(true);
  } catch (err) {
    showToast(err.message, true);
  }
});

// --- LIGHTBOX ---
$("close-lightbox-btn").addEventListener("click", () => $("lightbox-modal").classList.add("hidden"));
$("lightbox-modal").addEventListener("click", (e) => {
  if (e.target === $("lightbox-modal")) $("lightbox-modal").classList.add("hidden");
});
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    $("lightbox-modal").classList.add("hidden");
    $("quarantine-modal").classList.add("hidden");
    $("album-inspect-modal").classList.add("hidden");
  }
});

// --- TAB 4: PLEX ALBUMS ---
const ALBUMS_PAGE_SIZE = 24;

$("alb-gap").addEventListener("input", (e) => {
  $("alb-gap-val").textContent = `${e.target.value}h`;
});
$("alb-dist").addEventListener("input", (e) => {
  $("alb-dist-val").textContent = `${e.target.value} km`;
});

function resetAlbumOverrides() {
  state.albumExcludedIds.clear();
  state.albumRenames.clear();
  state.albumExcludedFiles.clear();
}

function hasAlbumOverrides() {
  return state.albumExcludedIds.size > 0 || state.albumRenames.size > 0 || state.albumExcludedFiles.size > 0;
}

async function fetchAllAlbumIds(rootDir, totalAlbums) {
  const ids = [];
  const pages = Math.max(1, Math.ceil(totalAlbums / 100));
  for (let p = 1; p <= pages; p++) {
    const data = await apiJson(`/api/albums/page?root_dir=${encodeURIComponent(rootDir)}&page=${p}&page_size=100`);
    for (const a of data.items || []) ids.push(a.album_id);
  }
  return ids;
}

async function loadAlbumsPage(page = 1) {
  if (!state.albumRoot) return;
  state.albumPage = page;
  const data = await apiJson(
    `/api/albums/page?root_dir=${encodeURIComponent(state.albumRoot)}&page=${page}&page_size=${ALBUMS_PAGE_SIZE}`
  );
  state.albumPageItems = data.items || [];
  state.albumTotal = data.total || 0;
  renderAlbumsGrid();
}

function renderAlbumsGrid() {
  $("alb-results").classList.remove("hidden");
  const includedCount = Math.max(0, state.albumTotal - state.albumExcludedIds.size);
  $("alb-summary").innerHTML = `
    <span><strong>${state.albumTotalMedia}</strong> files</span>
    <span><strong>${state.albumTotal}</strong> albums (${state.albumUnlocatedCount} unlocated files)</span>
    <span>Selected for export: <strong>${includedCount}</strong> / ${state.albumTotal}</span>
  `;

  const grid = $("alb-grid");
  grid.innerHTML = "";
  const frag = document.createDocumentFragment();
  for (const alb of state.albumPageItems) {
    const excluded = state.albumExcludedIds.has(alb.album_id);
    const customName = state.albumRenames.get(alb.album_id) ?? alb.folder_name;
    const exclFilesCount = (state.albumExcludedFiles.get(alb.album_id) || new Set()).size;

    const card = document.createElement("div");
    card.className = `album-card ${excluded ? "is-excluded" : ""}`;

    let collageHtml = "";
    if (alb.preview_paths && alb.preview_paths.length > 0) {
      const singleCls = alb.preview_paths.length === 1 ? "album-collage-single" : "";
      const imgs = alb.preview_paths
        .slice(0, 4)
        .map((p) => `<img src="${imageUrl(p, 1)}" loading="lazy" alt="" data-path="${esc(p)}" />`)
        .join("");
      collageHtml = `<div class="album-collage ${singleCls}">${imgs}</div>`;
    } else {
      collageHtml = `<div class="album-collage-video">VIDEO (${alb.video_count})</div>`;
    }

    card.innerHTML = `
      ${collageHtml}
      <div class="album-body">
        <div class="row spread">
          <label class="checkbox-field" style="margin:0">
            <input type="checkbox" class="alb-inc-cb" ${excluded ? "" : "checked"} />
            <strong>${esc(alb.name)}</strong>
          </label>
        </div>
        <div class="muted" style="font-size:12px">
          ${alb.photo_count} photos &middot; ${alb.video_count} videos &middot; ${formatBytes(alb.total_bytes)}
          ${exclFilesCount ? `<span style="color:var(--warn)"> (${exclFilesCount} excluded)</span>` : ""}
        </div>
        <input type="text" class="album-rename-input" value="${esc(customName)}" title="Export folder name" />
        <div class="row spread">
          <span class="badge badge-neutral">${esc(alb.place)}</span>
          <button type="button" class="btn btn-secondary btn-sm alb-inspect-btn">Inspect (${alb.total_count})</button>
        </div>
      </div>
    `;

    card.querySelectorAll(".album-collage img").forEach((img) => {
      img.addEventListener("click", () => openLightbox(img.dataset.path, alb.name));
    });
    const cb = card.querySelector(".alb-inc-cb");
    cb.addEventListener("change", () => {
      if (cb.checked) state.albumExcludedIds.delete(alb.album_id);
      else state.albumExcludedIds.add(alb.album_id);
      renderAlbumsGrid();
    });
    const renameInput = card.querySelector(".album-rename-input");
    renameInput.addEventListener("change", () => {
      const val = renameInput.value.trim();
      if (!val || val === alb.folder_name) state.albumRenames.delete(alb.album_id);
      else state.albumRenames.set(alb.album_id, val);
    });
    card.querySelector(".alb-inspect-btn").addEventListener("click", () => openAlbumInspect(alb.album_id));
    frag.appendChild(card);
  }
  grid.appendChild(frag);

  const totalPages = Math.max(1, Math.ceil(state.albumTotal / ALBUMS_PAGE_SIZE));
  renderPagination($("alb-pagination"), state.albumPage, totalPages, state.albumTotal, ALBUMS_PAGE_SIZE, (p) => {
    loadAlbumsPage(p);
    $("alb-results").scrollIntoView({ behavior: "smooth" });
  });
}

$("alb-scan-btn").addEventListener("click", async () => {
  const rootDir = $("alb-root").value.trim();
  if (!rootDir) return showToast("Enter a source media folder path", true);
  rememberRootDir(rootDir);

  $("alb-scan-btn").disabled = true;
  $("alb-recluster-btn").disabled = true;
  try {
    const job = await apiJson("/api/albums/scan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        root_dir: rootDir,
        max_gap_hours: Number($("alb-gap").value),
        max_distance_km: Number($("alb-dist").value),
      }),
    });
    const res = await pollJob(job.job_id, (j) => updateProgressUI("alb", j));
    $("alb-progress").classList.add("hidden");
    if (!res) return;
    state.albumRoot = res.root_dir;
    state.albumTotalMedia = res.total_media;
    state.albumTotal = res.album_count;
    state.albumUnlocatedCount = res.unlocated_count;
    resetAlbumOverrides();
    state.albumKnownIds = await fetchAllAlbumIds(res.root_dir, res.album_count);
    await loadAlbumsPage(1);
    $("alb-recluster-btn").disabled = false;
    if (res.warnings && res.warnings.length) showToast(res.warnings[0], true);
  } catch (err) {
    $("alb-progress").classList.add("hidden");
    showToast(err.message, true);
  } finally {
    $("alb-scan-btn").disabled = false;
  }
});

$("alb-recluster-btn").addEventListener("click", async () => {
  if (!state.albumRoot) return;
  if (hasAlbumOverrides() && !window.confirm("Re-clustering will clear your manual renames and exclusions. Continue?")) {
    return;
  }
  const btn = $("alb-recluster-btn");
  btn.disabled = true;
  btn.textContent = "Re-clustering...";
  try {
    const res = await apiJson("/api/albums/recluster", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        root_dir: state.albumRoot,
        max_gap_hours: Number($("alb-gap").value),
        max_distance_km: Number($("alb-dist").value),
      }),
    });
    state.albumTotalMedia = res.total_media;
    state.albumTotal = res.album_count;
    state.albumUnlocatedCount = res.unlocated_count;
    resetAlbumOverrides();
    state.albumKnownIds = await fetchAllAlbumIds(state.albumRoot, res.album_count);
    await loadAlbumsPage(1);
  } catch (err) {
    showToast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Re-cluster";
  }
});

$("alb-select-all-btn").addEventListener("click", () => {
  state.albumExcludedIds.clear();
  renderAlbumsGrid();
});
$("alb-exclude-all-btn").addEventListener("click", () => {
  state.albumExcludedIds = new Set(state.albumKnownIds);
  renderAlbumsGrid();
});

async function openAlbumInspect(albumId, page = 1) {
  state.albumInspectId = albumId;
  state.albumInspectPage = page;
  $("album-inspect-modal").classList.remove("hidden");
  $("alb-inspect-tbody").innerHTML = `<tr><td colspan="5" class="muted">Loading...</td></tr>`;
  try {
    const data = await apiJson(
      `/api/albums/${encodeURIComponent(albumId)}/items?root_dir=${encodeURIComponent(state.albumRoot)}&page=${page}&page_size=${TRIAGE_PAGE_SIZE}`
    );
    $("alb-inspect-title").textContent = `${data.name} (${data.total} items)`;
    const exclSet = state.albumExcludedFiles.get(albumId) || new Set();
    const tbody = $("alb-inspect-tbody");
    tbody.innerHTML = "";
    const frag = document.createDocumentFragment();
    for (const it of data.items || []) {
      const tr = document.createElement("tr");
      const included = !exclSet.has(it.path);
      const previewHtml = it.is_video
        ? `<div class="file-badge">VIDEO</div>`
        : `<img class="thumb" src="${imageUrl(it.path, 1)}" loading="lazy" alt="" />`;
      tr.innerHTML = `
        <td><input type="checkbox" class="alb-item-cb" ${included ? "checked" : ""} /></td>
        <td>${previewHtml}</td>
        <td>${esc(it.rel_path)}</td>
        <td style="white-space:nowrap">${esc(it.timestamp)}</td>
        <td style="text-align:right;white-space:nowrap">${formatBytes(it.size_bytes)}</td>
      `;
      const cb = tr.querySelector(".alb-item-cb");
      cb.addEventListener("change", () => {
        if (!state.albumExcludedFiles.has(albumId)) state.albumExcludedFiles.set(albumId, new Set());
        const s = state.albumExcludedFiles.get(albumId);
        if (cb.checked) s.delete(it.path);
        else s.add(it.path);
        if (s.size === 0) state.albumExcludedFiles.delete(albumId);
        renderAlbumsGrid();
      });
      const thumb = tr.querySelector("img.thumb");
      if (thumb) thumb.addEventListener("click", () => openLightbox(it.path, it.rel_path));
      frag.appendChild(tr);
    }
    tbody.appendChild(frag);
    const totalPages = Math.max(1, Math.ceil((data.total || 0) / TRIAGE_PAGE_SIZE));
    renderPagination($("alb-inspect-pagination"), page, totalPages, data.total || 0, TRIAGE_PAGE_SIZE, (p) => {
      openAlbumInspect(albumId, p);
    });
  } catch (err) {
    showToast(err.message, true);
  }
}

$("close-alb-inspect-btn").addEventListener("click", () => $("album-inspect-modal").classList.add("hidden"));

async function runAlbumExport(modeOverride = null) {
  if (!state.albumRoot) return;
  const targetDir = $("alb-target").value.trim();
  if (!targetDir) return showToast("Enter a target Plex library folder path", true);

  const mode = modeOverride || $("alb-mode").value;
  const albums = [];
  for (const id of state.albumKnownIds) {
    if (state.albumExcludedIds.has(id)) continue;
    albums.push({
      album_id: id,
      folder_name: state.albumRenames.get(id) || null,
      excluded_paths: Array.from(state.albumExcludedFiles.get(id) || []),
    });
  }
  if (!albums.length) return showToast("Select at least one album to export", true);

  if (!modeOverride) {
    if (!window.confirm(`Export ${albums.length} selected album(s) to:\n${targetDir}\n\nMode: ${mode}`)) {
      return;
    }
  }

  $("alb-export-btn").disabled = true;
  try {
    const resp = await fetch("/api/albums/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ root_dir: state.albumRoot, target_dir: targetDir, mode, albums }),
    });
    const data = await resp.json().catch(() => ({}));
    if (resp.status === 409 && data.code === "EXDEV") {
      if (window.confirm(`${data.detail}\n\nSwitch to Copy mode and export now?`)) {
        $("alb-mode").value = "copy";
        return await runAlbumExport("copy");
      }
      return;
    }
    if (!resp.ok) throw new Error(data.detail || `Export failed (${resp.status})`);

    const res = await pollJob(data.job_id, (j) => updateProgressUI("alb", j));
    $("alb-progress").classList.add("hidden");
    if (!res) return;
    $("alb-export-summary").textContent =
      `Exported ${res.exported_count} files (${res.skipped_count} unchanged, ${res.pruned_count} pruned, ${res.error_count} errors) to ${res.target_dir}`;
    showToast(`Exported ${res.album_count} albums (${res.exported_count} new links/copies)`);
  } catch (err) {
    $("alb-progress").classList.add("hidden");
    showToast(err.message, true);
  } finally {
    $("alb-export-btn").disabled = false;
  }
}

$("alb-export-btn").addEventListener("click", () => runAlbumExport());

refreshStatus();
