const FEED_URL = "https://telemetry.aurorasilicon.org/v1/public/gpubench";

const byId = (id) => document.getElementById(id);

function clearNode(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function el(tag, attrs, text) {
  const node = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") node.className = v;
      else node.setAttribute(k, v);
    }
  }
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function formatUtc(iso) {
  if (!iso) return "—";
  return iso.replace("T", " ").replace(/\.\d+Z$/, "Z");
}

function formatHighlights(highlights) {
  if (!Array.isArray(highlights) || !highlights.length) return "—";
  return highlights
    .slice(0, 3)
    .map((h) => `${h.test}: ${h.median}${h.unit ? " " + h.unit : ""}`)
    .join(" · ");
}

function populateSelect(select, values, allLabel) {
  const current = select.value;
  clearNode(select);
  select.appendChild(el("option", { value: "" }, allLabel));
  for (const val of values) {
    select.appendChild(el("option", { value: val }, val));
  }
  select.value = values.includes(current) ? current : "";
}

function renderGroupsTable(container, groups) {
  clearNode(container);
  if (!groups.length) {
    container.appendChild(
      el("p", { class: "community-empty" }, "No crowdsourced benchmark submissions match the current filter yet."),
    );
    return;
  }

  const table = el("table", { class: "community-table" });
  const thead = el("thead");
  const headRow = el("tr");
  for (const col of ["Device", "OS / API", "Runs", "Rows (ok/skip/fail)", "Latest Stack", "Median Highlights"]) {
    headRow.appendChild(el("th", { scope: "col" }, col));
  }
  thead.appendChild(headRow);
  table.appendChild(thead);

  const tbody = el("tbody");
  for (const g of groups) {
    const tr = el("tr");
    const devCell = el("td");
    devCell.appendChild(el("div", { class: "community-strong" }, g.device));
    if (g.gpu_name) devCell.appendChild(el("div", { class: "community-muted" }, g.gpu_name));
    tr.appendChild(devCell);

    tr.appendChild(el("td", { class: "community-mono" }, `${g.os} / ${g.api}`));
    tr.appendChild(el("td", { class: "community-mono" }, String(g.submissions)));
    tr.appendChild(el("td", { class: "community-mono" }, `${g.ok} / ${g.skip} / ${g.fail}`));

    const stackParts = [];
    if (g.kernel) stackParts.push(g.kernel);
    if (g.mesa_sha) stackParts.push(`mesa ${g.mesa_sha}`);
    tr.appendChild(el("td", { class: "community-mono community-muted" }, stackParts.join(" · ") || "—"));
    tr.appendChild(el("td", { class: "community-mono" }, formatHighlights(g.highlights)));
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  container.appendChild(table);
}

function renderRecentTable(container, runs) {
  clearNode(container);
  if (!runs.length) return;
  const table = el("table", { class: "community-table" });
  const thead = el("thead");
  const headRow = el("tr");
  for (const col of ["Submitted (UTC)", "Device", "OS / API", "Kernel", "Mesa", "Rows (ok/skip/fail)"]) {
    headRow.appendChild(el("th", { scope: "col" }, col));
  }
  thead.appendChild(headRow);
  table.appendChild(thead);

  const tbody = el("tbody");
  for (const r of runs) {
    const tr = el("tr");
    tr.appendChild(el("td", { class: "community-mono" }, formatUtc(r.submitted_at)));
    tr.appendChild(el("td", { class: "community-strong" }, r.device));
    tr.appendChild(el("td", { class: "community-mono" }, `${r.os} / ${r.api}`));
    tr.appendChild(el("td", { class: "community-mono community-muted" }, r.kernel || "—"));
    tr.appendChild(el("td", { class: "community-mono community-muted" }, r.mesa_sha || "—"));
    tr.appendChild(el("td", { class: "community-mono" }, `${r.ok} / ${r.skip} / ${r.fail}`));
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  container.appendChild(table);
}

async function initCommunity() {
  const section = byId("community-benchmarks");
  if (!section) return;

  const badge = byId("community-badge");
  const status = byId("community-status");
  const deviceSel = byId("community-device");
  const apiSel = byId("community-api");
  const groupsBox = byId("community-groups");
  const recentWrap = byId("community-recent-wrap");
  const recentSummary = byId("community-recent-summary");
  const recentBox = byId("community-recent");

  let feed = null;

  function render() {
    if (!feed) return;
    const dev = deviceSel.value;
    const api = apiSel.value;
    const filteredGroups = (feed.groups || []).filter(
      (g) => (!dev || g.device === dev) && (!api || g.api === api),
    );
    const filteredRuns = (feed.recent_runs || []).filter(
      (r) => (!dev || r.device === dev) && (!api || r.api === api),
    );

    renderGroupsTable(groupsBox, filteredGroups);
    if (filteredRuns.length) {
      recentWrap.hidden = false;
      recentSummary.textContent = `Recent community runs (${filteredRuns.length})`;
      renderRecentTable(recentBox, filteredRuns);
    } else {
      recentWrap.hidden = true;
    }
  }

  deviceSel.addEventListener("change", render);
  apiSel.addEventListener("change", render);

  try {
    const res = await fetch(FEED_URL, { mode: "cors" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (!data || !data.ok) throw new Error("Invalid telemetry feed");
    feed = data;

    const total = data.totals?.submissions ?? 0;
    const devicesCount = data.totals?.devices ?? 0;
    badge.textContent = `${total} submission${total === 1 ? "" : "s"} · ${devicesCount} device${devicesCount === 1 ? "" : "s"}`;
    status.textContent =
      total > 0
        ? `Showing ${data.totals.sampled} sampled community run(s) (${data.totals.ok_rows} ok, ${data.totals.skip_rows} skip, ${data.totals.fail_rows} fail rows) · updated ${formatUtc(data.generated_at)}`
        : "No community benchmark runs submitted yet. Run tools/bench.sh --device my-device --upload to contribute the first run.";

    const devices = [...new Set((data.groups || []).map((g) => g.device))].sort();
    const apis = [...new Set((data.groups || []).map((g) => g.api))].sort();
    populateSelect(deviceSel, devices, "All devices");
    populateSelect(apiSel, apis, "All APIs");
    render();
  } catch {
    badge.textContent = "Unavailable";
    status.textContent = "Could not load live crowdsourced benchmarks from telemetry.aurorasilicon.org.";
  }
}

initCommunity();
