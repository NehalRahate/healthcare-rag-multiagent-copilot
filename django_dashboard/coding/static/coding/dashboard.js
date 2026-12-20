// ICD/CPT coding dashboard: upload -> FastAPI RAG predict -> review -> submit.
// All data is loaded from Django AJAX endpoints that proxy FastAPI.
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const csrf = () => document.querySelector("[name=csrfmiddlewaretoken]").value;
  const state = { caseId: null, predictions: [], selected: new Map(), rejected: new Set(), file: null };

  function toast(message, isError) {
    const el = document.createElement("div");
    el.className = "toast" + (isError ? " error" : "");
    el.textContent = message;
    $("toasts").appendChild(el);
    setTimeout(() => el.remove(), 5200);
  }

  function setStep(name) {
    const order = ["upload", "extract", "predict", "review", "submit"];
    document.querySelectorAll("#steps li").forEach((li) => {
      const i = order.indexOf(li.dataset.step), cur = order.indexOf(name);
      li.className = i < cur ? "done" : i === cur ? "active" : "";
    });
  }

  async function api(url, options) {
    const response = await fetch(url, Object.assign(
      { headers: { "X-CSRFToken": csrf() } }, options || {}));
    const data = await response.json().catch(() => ({}));
    if (!response.ok && response.status !== 207) {
      throw new Error(data.error || ("Request failed (" + response.status + ")"));
    }
    return data;
  }

  // ---- upload / predict ---------------------------------------------------
  const dropZone = $("dropZone"), pdfInput = $("pdfInput");
  dropZone.addEventListener("click", () => pdfInput.click());
  ["dragover", "dragenter"].forEach((e) => dropZone.addEventListener(e, (ev) => {
    ev.preventDefault(); dropZone.classList.add("dragging");
  }));
  ["dragleave", "drop"].forEach((e) => dropZone.addEventListener(e, (ev) => {
    ev.preventDefault(); dropZone.classList.remove("dragging");
  }));
  dropZone.addEventListener("drop", (ev) => chooseFile(ev.dataTransfer.files[0]));
  pdfInput.addEventListener("change", () => chooseFile(pdfInput.files[0]));

  function chooseFile(file) {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      toast("Please choose a PDF clinical document.", true); return;
    }
    state.file = file;
    $("fileName").textContent = "📎 " + file.name + " (" + Math.round(file.size / 1024) + " KB)";
    $("predictBtn").disabled = false;
    setStep("extract");
  }

  async function runPredict(requestFn, label) {
    setStep("predict");
    toast(label + " — FastAPI is extracting, redacting and RAG-predicting…");
    try {
      const data = await requestFn();
      state.caseId = data.case_id;
      state.predictions = data.predictions || [];
      state.selected.clear(); state.rejected.clear();
      $("caseRef").textContent = data.case_ref ? "· " + data.case_ref + " · " + data.source_name : "";
      $("predictEmpty").hidden = true;
      const abstain = $("abstainBox");
      abstain.hidden = !data.abstained;
      if (data.abstained) abstain.textContent = "🤔 Abstained: " + data.abstention_reason;
      $("excerptBox").hidden = false;
      $("excerptText").textContent = data.redacted_excerpt || "";
      const redactions = Object.entries(data.pii_redactions || {});
      $("redactionInfo").textContent = redactions.length
        ? "PII redacted before prediction/storage: " + redactions.map(([k, v]) => k + " ×" + v).join(", ")
        : "No PII patterns detected in this document.";
      // Pre-accept high-confidence predictions; coder can reject any.
      state.predictions.forEach((p) => {
        if (!p.low_confidence) state.selected.set(p.code, toSelected(p, "predicted"));
      });
      renderPredictions(); renderChips(); drawChart(); updateStats(data.stats);
      setStep("review");
      toast("Predicted " + state.predictions.length + " codes. Review, then Submit.");
    } catch (err) {
      setStep("upload");
      toast(err.message, true);
    }
  }

  $("predictBtn").addEventListener("click", () => runPredict(() => {
    const form = new FormData();
    form.append("file", state.file);
    return api("/api/predict/", { method: "POST", body: form });
  }, "Uploading PDF"));

  $("sampleBtn").addEventListener("click", () => runPredict(() =>
    api("/api/predict/", { method: "POST",
      headers: { "X-CSRFToken": csrf(), "Content-Type": "application/json" },
      body: JSON.stringify({ text: window.SAMPLE_NOTE, source_name: "sample_clinical_note.txt" }) }),
    "Running sample note"));

  $("pasteBtn").addEventListener("click", () => {
    const text = $("pasteText").value.trim();
    if (!text) { toast("Paste some clinical text first.", true); return; }
    runPredict(() => api("/api/predict/", { method: "POST",
      headers: { "X-CSRFToken": csrf(), "Content-Type": "application/json" },
      body: JSON.stringify({ text: text, source_name: "pasted-text" }) }), "Predicting from text");
  });

  // ---- prediction cards -----------------------------------------------------
  function toSelected(p, source) {
    return { code: p.code, type: p.type, description: p.description,
             source: source, confidence: p.confidence != null ? p.confidence : null };
  }

  function codeCard(p) {
    const card = document.createElement("div");
    card.className = "code-card" + (p.low_confidence ? " low" : "")
      + (state.rejected.has(p.code) ? " rejected" : "");
    const pct = Math.round((p.confidence || 0) * 100);
    const evidence = (p.evidence || []).map((ev) =>
      '<div class="evidence"><span class="page">p.' + ev.page + '</span> “'
      + escapeHtml(ev.text) + '”</div>').join("");
    card.innerHTML =
      '<div class="code-head"><span><span class="code-badge">' + p.code + '</span> '
      + '<span class="type-tag">' + p.type + '</span></span>'
      + '<strong>' + pct + '%</strong></div>'
      + '<div>' + escapeHtml(p.description) + '</div>'
      + '<div class="conf-bar"><div class="conf-fill" style="width:' + pct + '%"></div></div>'
      + '<div class="muted">' + (p.low_confidence ? "⚠️ low confidence — verify carefully · " : "")
      + 'hybrid ' + p.retrieval.hybrid_score + ' · cues: '
      + escapeHtml((p.matched_cues || []).join(", ")) + '</div>'
      + evidence
      + '<div class="code-actions">'
      + '<button class="accept' + (state.selected.has(p.code) ? " on" : "") + '">✓ Accept</button>'
      + '<button class="reject' + (state.rejected.has(p.code) ? " on" : "") + '">✗ Reject</button></div>';
    card.querySelector(".accept").addEventListener("click", () => {
      state.rejected.delete(p.code);
      state.selected.set(p.code, toSelected(p, "predicted"));
      renderPredictions(); renderChips();
    });
    card.querySelector(".reject").addEventListener("click", () => {
      state.selected.delete(p.code);
      state.rejected.add(p.code);
      renderPredictions(); renderChips();
    });
    return card;
  }

  function renderPredictions() {
    const icd = $("icdList"), cpt = $("cptList");
    icd.innerHTML = ""; cpt.innerHTML = "";
    state.predictions.forEach((p) =>
      (p.type === "ICD-10" ? icd : cpt).appendChild(codeCard(p)));
    if (!icd.children.length) icd.innerHTML = '<p class="muted">No ICD-10 predictions.</p>';
    if (!cpt.children.length) cpt.innerHTML = '<p class="muted">No CPT predictions.</p>';
  }

  function drawChart() {
    const canvas = $("confidenceChart"), ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const items = state.predictions.slice(0, 8);
    if (!items.length) return;
    ctx.font = "12px sans-serif"; ctx.fillStyle = "#334155";
    ctx.fillText("Prediction confidence", 4, 14);
    items.forEach((p, i) => {
      const y = 28 + i * 18, w = (canvas.width - 150) * (p.confidence || 0);
      ctx.fillStyle = "#0f172a"; ctx.fillText(p.code, 4, y + 10);
      ctx.fillStyle = p.low_confidence ? "#d97706" : "#0d9488";
      ctx.fillRect(70, y, w, 11);
      ctx.fillStyle = "#334155";
      ctx.fillText(Math.round(p.confidence * 100) + "%", 76 + w, y + 10);
    });
  }

  // ---- catalog search -------------------------------------------------------
  let searchTimer;
  function queueSearch() {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(runSearch, 300);
  }
  $("searchInput").addEventListener("input", queueSearch);
  $("searchType").addEventListener("change", runSearch);

  async function runSearch() {
    const q = encodeURIComponent($("searchInput").value.trim());
    const type = encodeURIComponent($("searchType").value);
    try {
      const data = await api("/api/codes/?query=" + q + "&type=" + type);
      const box = $("searchResults");
      box.innerHTML = "";
      (data.codes || []).slice(0, 10).forEach((entry) => {
        const row = document.createElement("div");
        row.className = "code-card";
        row.innerHTML = '<div class="code-head"><span><span class="code-badge">'
          + entry.code + '</span> <span class="type-tag">' + entry.type
          + '</span></span></div><div>' + escapeHtml(entry.description) + '</div>'
          + '<div class="code-actions"><button class="accept">＋ Add code</button></div>';
        row.querySelector("button").addEventListener("click", () => {
          state.rejected.delete(entry.code);
          state.selected.set(entry.code, toSelected(entry, "manual"));
          renderChips(); renderPredictions();
          toast(entry.code + " added manually.");
        });
        box.appendChild(row);
      });
      if (!box.children.length) box.innerHTML = '<p class="muted">No catalog matches.</p>';
    } catch (err) { toast(err.message, true); }
  }
  runSearch();

  // ---- selected chips + submit ----------------------------------------------
  function renderChips() {
    const box = $("selectedChips");
    box.innerHTML = "";
    if (!state.selected.size) {
      box.innerHTML = '<span class="muted">No codes selected yet — accept predictions or add from search.</span>';
    }
    state.selected.forEach((entry) => {
      const chip = document.createElement("span");
      chip.className = "chip";
      chip.textContent = entry.code + " · " + entry.type + " ";
      const remove = document.createElement("button");
      remove.textContent = "×"; remove.title = "Remove " + entry.code;
      remove.addEventListener("click", () => {
        state.selected.delete(entry.code); renderChips(); renderPredictions();
      });
      chip.appendChild(remove);
      box.appendChild(chip);
    });
    $("submitBtn").disabled = !state.selected.size;
  }

  $("submitBtn").addEventListener("click", async () => {
    const btn = $("submitBtn");
    btn.disabled = true; btn.textContent = "⏳ Saving to Django DB + FastAPI DB…";
    setStep("submit");
    try {
      const data = await api("/api/submit/", { method: "POST",
        headers: { "X-CSRFToken": csrf(), "Content-Type": "application/json" },
        body: JSON.stringify({
          case_id: state.caseId,
          codes: Array.from(state.selected.values()),
          coder_notes: $("coderNotes").value.trim(),
        }) });
      const result = $("submitResult");
      result.hidden = false;
      result.className = data.status === "submitted" ? "" : "partial";
      result.innerHTML = "<strong>" + escapeHtml(data.message) + "</strong><br>"
        + "Django submission ID: <strong>" + data.django_submission_id + "</strong><br>"
        + "FastAPI receipt ID: <strong>" + (data.fastapi_receipt_id || "— (not saved)") + "</strong>"
        + (data.fastapi_error ? "<br>⚠️ " + escapeHtml(data.fastapi_error) : "");
      updateStats(data.stats); renderHistory(data.history);
      toast(data.status === "submitted"
        ? "✅ Submitted — saved in both databases." : "⚠️ Partial save — see message.",
        data.status !== "submitted");
    } catch (err) {
      toast(err.message, true);
    } finally {
      btn.textContent = "🚀 SUBMIT — save to Django DB + FastAPI DB";
      btn.disabled = !state.selected.size;
    }
  });

  // ---- stats / history --------------------------------------------------------
  function updateStats(stats) {
    if (!stats) return;
    document.querySelectorAll("[data-stat]").forEach((el) => {
      const value = stats[el.dataset.stat];
      el.textContent = value == null ? "—" : value;
    });
  }

  function renderHistory(rows) {
    const body = $("historyBody");
    body.innerHTML = "";
    if (!rows || !rows.length) {
      body.innerHTML = '<tr><td colspan="6" class="muted">No submissions yet.</td></tr>';
      return;
    }
    rows.forEach((row) => {
      const tr = document.createElement("tr");
      [row.id, row.fastapi_receipt_id || "—", row.case_ref,
       (row.codes || []).join(", "), row.status, row.created_at]
        .forEach((value) => {
          const td = document.createElement("td");
          td.textContent = value; tr.appendChild(td);
        });
      body.appendChild(tr);
    });
  }

  function escapeHtml(text) {
    return String(text || "").replace(/[&<>"']/g, (c) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[c]));
  }
})();
