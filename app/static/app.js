"use strict";

const $ = (id) => document.getElementById(id);
const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
}[c]));

const SAMPLE_QUESTIONS = [
  "How long does a standard prior authorization decision take?",
  "What is the ICD-10 code for type 2 diabetes in the policy?",
  "Why is metformin taken with food?",
  "How late can I cancel an appointment free of charge?",
  "What is the hospital cafeteria menu for Sunday?",
  "I have chest pain and difficulty breathing",
];

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const message = data.detail?.message || data.detail || response.statusText;
    throw new Error(message);
  }
  return data;
}

function renderSamples() {
  $("sampleQuestions").innerHTML = SAMPLE_QUESTIONS.map((q) =>
    `<button type="button" class="chip" data-q="${esc(q)}">${esc(q)}</button>`).join("");
  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => { $("question").value = chip.dataset.q; ask(); });
  });
}

async function loadHealthAndDocs() {
  try {
    const health = await api("/health");
    $("health").innerHTML =
      `● Backend ok<br>${health.documents} documents · ${health.chunks_indexed} chunks indexed`;
  } catch {
    $("health").textContent = "Backend unreachable";
  }
  try {
    const { documents } = await api("/documents");
    $("documentsList").innerHTML = documents.map((d) =>
      `<li><span>${esc(d.source)}</span>
       <span class="meta">${esc(d.modality)} · ${d.chunks} chunks · ${esc(d.status)}</span></li>`
    ).join("");
  } catch { /* documents panel stays empty */ }
}

function renderResult(result) {
  $("answerBox").classList.remove("hidden");
  const badges = [
    `<span class="badge ${result.grounded ? "ok" : "bad"}">${result.grounded ? "Grounded" : "Abstained / escalated"}</span>`,
    `<span class="badge">route: ${esc(result.route)}</span>`,
    `<span class="badge">${esc(result.generation)}</span>`,
    `<span class="badge">run ${esc(result.run_id)}</span>`,
  ];
  if (result.needs_human_approval) badges.push('<span class="badge bad">human approval flagged</span>');
  $("answerMeta").innerHTML = badges.join("");
  $("answerText").textContent = result.answer;
  $("summaryText").textContent = result.summary;
  $("codesBox").innerHTML = (result.suggested_codes || []).map((c) =>
    `<span class="code-pill">${esc(c.code)} · ${Math.round(c.confidence * 100)}% · ${esc(c.source)}</span>`
  ).join("");

  $("traceList").innerHTML = result.trace.map((step) =>
    `<li><span class="node">${esc(step.node)}</span>
       <span class="ms">${step.duration_ms} ms</span>
       <div class="detail"><strong>${esc(step.action)}</strong> — ${esc(step.detail)}</div></li>`
  ).join("");

  $("citationsList").innerHTML = result.citations.length
    ? result.citations.map((c) =>
        `<div class="citation"><span class="src">${esc(c.source)}</span>
           <div class="scores">hybrid ${c.score} · tf-idf ${c.tfidf_score} · bm25 ${c.bm25_score} · ${esc(c.modality)}</div>
           ${esc(c.text)}</div>`).join("")
    : '<p class="empty">No citations — the system abstained or escalated instead of guessing.</p>';
}

async function ask() {
  const question = $("question").value.trim();
  if (!question) return;
  const btn = $("askBtn");
  btn.disabled = true; btn.textContent = "Agents working…";
  try {
    renderResult(await api("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, top_k: 4 }),
    }));
  } catch (error) {
    $("answerBox").classList.remove("hidden");
    $("answerText").textContent = `Error: ${error.message}`;
  } finally {
    btn.disabled = false; btn.textContent = "Ask agents";
  }
}

async function ingest() {
  const modality = $("modality").value;
  const status = $("ingestStatus");
  status.textContent = "Ingesting…";
  try {
    let result;
    if (modality === "file") {
      const file = $("docFile").files[0];
      if (!file) throw new Error("Choose a file first.");
      const form = new FormData();
      form.append("file", file);
      form.append("caption", $("docCaption").value);
      result = await api("/ingest/file", { method: "POST", body: form });
    } else {
      result = await api("/ingest/text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source: $("docSource").value.trim() || "document.txt",
          text: $("docText").value,
          modality,
        }),
      });
    }
    status.textContent =
      `${result.source}: ${result.status}, ${result.chunks} chunk(s) indexed` +
      (result.detail ? ` — ${result.detail}` : "");
    await loadHealthAndDocs();
  } catch (error) {
    status.textContent = `Error: ${error.message}`;
  }
}

async function evaluate() {
  const btn = $("evalBtn");
  btn.disabled = true; btn.textContent = "Evaluating…";
  try {
    const m = await api("/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ top_k: 4 }),
    });
    const pct = (v) => `${Math.round(v * 100)}%`;
    $("metricsBox").innerHTML = [
      [pct(m.recall_at_k), `recall@${m.k}`],
      [pct(m.grounded_rate), "grounded rate"],
      [pct(m.abstention_accuracy), "abstention accuracy"],
      [m.questions, "golden questions"],
    ].map(([value, label]) =>
      `<div class="metric"><div class="value">${value}</div><div class="label">${label}</div></div>`
    ).join("");
    $("evalRows").innerHTML =
      "<table><tr><th>Question</th><th>Expected</th><th>Cited</th><th>OK</th></tr>" +
      m.rows.map((r) => {
        const ok = r.answerable ? (r.recall_hit && r.grounded) : r.abstained;
        return `<tr><td>${esc(r.question)}</td><td>${esc(r.expected_source || "—")}</td>
                <td>${esc(r.cited_documents.join(", ") || "—")}</td><td>${ok ? "✓" : "✗"}</td></tr>`;
      }).join("") + "</table>";
  } catch (error) {
    $("metricsBox").innerHTML = `<p class="empty">Error: ${esc(error.message)}</p>`;
  } finally {
    btn.disabled = false; btn.textContent = "Run evaluation";
  }
}

$("modality").addEventListener("change", (event) => {
  const isFile = event.target.value === "file";
  $("fileBox").classList.toggle("hidden", !isFile);
  $("pasteBox").classList.toggle("hidden", isFile);
});
$("askBtn").addEventListener("click", ask);
$("ingestBtn").addEventListener("click", ingest);
$("evalBtn").addEventListener("click", evaluate);
$("question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) ask();
});

renderSamples();
loadHealthAndDocs();
