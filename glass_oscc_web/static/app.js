(() => {
  const state = {
    models: [],
    classes: [],
    samples: [],
    stagedFile: null,
    stagedSamplePath: "",
    stagedPreviewUrl: "",
    stagedName: "",
    wsiFile: null,
    lastResult: null,
    loaderTicker: null,
  };

  const $ = (id) => document.getElementById(id);

  // ---------------------------------------------------------------------------
  // Ambient Bio-Photonic Cell Particles Canvas
  // ---------------------------------------------------------------------------
  function initBioCanvas() {
    const canvas = $("bio-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    let w = (canvas.width = window.innerWidth);
    let h = (canvas.height = window.innerHeight);

    window.addEventListener("resize", () => {
      w = canvas.width = window.innerWidth;
      h = canvas.height = window.innerHeight;
    });

    const particles = Array.from({ length: 38 }, (_, i) => ({
      x: Math.random() * w,
      y: Math.random() * h,
      r: 1.4 + Math.random() * 2.8,
      vx: (Math.random() - 0.5) * 0.35,
      vy: (Math.random() - 0.5) * 0.35,
      hue: i % 3 === 0 ? "255, 59, 107" : "34, 211, 238",
      alpha: 0.22 + Math.random() * 0.36,
    }));

    function draw() {
      ctx.clearRect(0, 0, w, h);
      for (let i = 0; i < particles.length; i++) {
        const p = particles[i];
        p.x += p.vx;
        p.y += p.vy;
        if (p.x < -10) p.x = w + 10;
        if (p.x > w + 10) p.x = -10;
        if (p.y < -10) p.y = h + 10;
        if (p.y > h + 10) p.y = -10;

        ctx.beginPath();
        ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${p.hue}, ${p.alpha})`;
        ctx.fill();

        for (let j = i + 1; j < particles.length; j++) {
          const q = particles[j];
          const dx = p.x - q.x;
          const dy = p.y - q.y;
          const dist2 = dx * dx + dy * dy;
          if (dist2 < 17000) {
            ctx.beginPath();
            ctx.moveTo(p.x, p.y);
            ctx.lineTo(q.x, q.y);
            ctx.strokeStyle = `rgba(34, 211, 238, ${(1 - dist2 / 17000) * 0.11})`;
            ctx.lineWidth = 0.8;
            ctx.stroke();
          }
        }
      }
      requestAnimationFrame(draw);
    }
    requestAnimationFrame(draw);
  }

  // ---------------------------------------------------------------------------
  // Navigation Switching
  // ---------------------------------------------------------------------------
  function switchView(viewKey) {
    document.querySelectorAll(".nav-link").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.nav === viewKey);
    });
    document.querySelectorAll(".view-section").forEach((sec) => {
      const match = sec.id === `view-${viewKey}`;
      sec.classList.toggle("hidden", !match);
      sec.classList.toggle("active", match);
    });
  }

  document.querySelectorAll("[data-nav]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.nav));
  });

  // ---------------------------------------------------------------------------
  // Populate Metadata & Samples
  // ---------------------------------------------------------------------------
  async function loadInitialState() {
    try {
      const res = await fetch("/api/status");
      const data = await res.json();
      state.models = data.models || [];
      state.classes = data.classes || [];
      $("gpu-label").textContent = `${data.device} · ${data.gpu_name}`;

      populateModelSelects();
      renderArchitectureTable();
      renderTaxonomyCards();
    } catch (err) {
      $("gpu-label").textContent = "Backend Error";
      console.error(err);
    }

    try {
      const sRes = await fetch("/api/samples");
      const sData = await sRes.json();
      state.samples = sData.samples || [];
      renderSamples();
    } catch {
      $("sample-count-label").textContent = "Unavailable";
    }
  }

  function populateModelSelects() {
    const sel = $("model-select");
    const wsiSel = $("wsi-model-select");
    sel.innerHTML = "";
    wsiSel.innerHTML = "";

    state.models.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.key;
      opt.textContent = `${m.name} (${m.acc}${m.available ? "" : " · missing"})`;
      opt.disabled = !m.available;
      sel.appendChild(opt);
      wsiSel.appendChild(opt.cloneNode(true));
    });

    const syncStats = () => {
      const m = state.models.find((item) => item.key === sel.value) || state.models[0];
      if (!m) return;
      $("stat-acc").textContent = m.acc;
      $("stat-f1").textContent = m.f1;
      $("stat-zoom").textContent = m.zoom_tag;
      $("hero-model-badge").textContent = `MODEL ${m.id} · ${m.badge}`;
    };
    sel.addEventListener("change", syncStats);
    syncStats();
  }

  function renderSamples() {
    const wrap = $("sample-pills");
    const label = $("sample-count-label");
    wrap.innerHTML = "";

    if (!state.samples.length) {
      label.textContent = "Drop local file above";
      return;
    }
    label.textContent = `${state.samples.length} curated tiles ready`;

    state.samples.forEach((s) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-chip";
      const thumbUrl = `/api/sample-image?path=${encodeURIComponent(s.path)}`;
      btn.innerHTML = `
        <img src="${thumbUrl}" alt="${s.short}" loading="lazy" />
        <span class="sample-dot" style="background:${s.color}"></span>
        <span>${s.zoom} · ${s.short}</span>
      `;
      btn.addEventListener("click", () => {
        document.querySelectorAll(".sample-chip").forEach((c) => c.classList.remove("active"));
        btn.classList.add("active");
        stageSample(s.path, thumbUrl, `${s.zoom} / ${s.cls} / ${s.name}`);
      });
      wrap.appendChild(btn);
    });
  }

  // ---------------------------------------------------------------------------
  // Staging Images & Drag-and-Drop
  // ---------------------------------------------------------------------------
  function stageFile(file) {
    state.stagedFile = file;
    state.stagedSamplePath = "";
    state.stagedName = file.name;
    document.querySelectorAll(".sample-chip").forEach((c) => c.classList.remove("active"));

    if (file.name.toLowerCase().match(/\.(tif|tiff|svs)$/)) {
      state.stagedPreviewUrl = "";
      $("staged-thumb").src = "/static/hero_bg.jpg";
    } else {
      const reader = new FileReader();
      reader.onload = (e) => {
        state.stagedPreviewUrl = e.target.result;
        $("staged-thumb").src = state.stagedPreviewUrl;
      };
      reader.readAsDataURL(file);
    }

    $("staged-name").textContent = file.name;
    $("dropzone-empty").classList.add("hidden");
    $("dropzone-selected").classList.remove("hidden");
  }

  function stageSample(path, url, displayName) {
    state.stagedFile = null;
    state.stagedSamplePath = path;
    state.stagedPreviewUrl = url;
    state.stagedName = displayName;

    $("staged-thumb").src = url;
    $("staged-name").textContent = displayName;
    $("dropzone-empty").classList.add("hidden");
    $("dropzone-selected").classList.remove("hidden");
  }

  function clearStaged() {
    state.stagedFile = null;
    state.stagedSamplePath = "";
    state.stagedPreviewUrl = "";
    state.stagedName = "";
    $("patch-file-input").value = "";
    document.querySelectorAll(".sample-chip").forEach((c) => c.classList.remove("active"));
    $("dropzone-selected").classList.add("hidden");
    $("dropzone-empty").classList.remove("hidden");
  }

  const dropzone = $("patch-dropzone");
  const fileInput = $("patch-file-input");

  dropzone.addEventListener("click", (e) => {
    if (e.target.id === "btn-clear-staged") return;
    fileInput.click();
  });
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  $("btn-clear-staged").addEventListener("click", (e) => {
    e.stopPropagation();
    clearStaged();
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) stageFile(fileInput.files[0]);
  });

  ["dragenter", "dragover"].forEach((evt) =>
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    })
  );
  ["dragleave", "drop"].forEach((evt) =>
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    })
  );
  dropzone.addEventListener("drop", (e) => {
    if (e.dataTransfer?.files?.length) stageFile(e.dataTransfer.files[0]);
  });

  // ---------------------------------------------------------------------------
  // Project-Themed Scan Theater Loader
  // ---------------------------------------------------------------------------
  const STAGE_MESSAGES = [
    ["Tokenizing 16× Multi-Scale Crops…", "Splitting ROI into localized 128² nuclear regions upsampled to 224²"],
    ["Running Bidirectional Cross-Attention…", "Cross-attending TileCNN edges with fine-tuned oral Phikon-B & frozen Phikon-A"],
    ["Applying TokenFiLM Modulation…", "Conditioning spatial feature channels and computing attention pooling weights"],
    ["Projecting onto S⁵¹¹ Hypersphere…", "Measuring ArcFace cosine similarity and evaluating OutlierRadiusGate512 boundary"],
  ];

  function startScanTheater() {
    $("results-section").classList.add("hidden");
    $("scan-theater").classList.remove("hidden");
    $("loader-scan-img").src = state.stagedPreviewUrl || "/static/hero_bg.jpg";
    $("btn-analyze").disabled = true;

    let step = 0;
    const applyStep = () => {
      const steps = document.querySelectorAll(".p-step");
      steps.forEach((el, idx) => el.classList.toggle("active", idx === step));
      const [title, sub] = STAGE_MESSAGES[step];
      $("loader-stage-title").textContent = title;
      $("loader-stage-sub").textContent = sub;
      step = (step + 1) % STAGE_MESSAGES.length;
    };
    applyStep();
    clearInterval(state.loaderTicker);
    state.loaderTicker = setInterval(applyStep, 650);

    $("scan-theater").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function stopScanTheater() {
    clearInterval(state.loaderTicker);
    $("scan-theater").classList.add("hidden");
    $("btn-analyze").disabled = false;
  }

  // ---------------------------------------------------------------------------
  // Single-Patch Analysis Request & Rendering
  // ---------------------------------------------------------------------------
  $("btn-analyze").addEventListener("click", async () => {
    if (!state.stagedFile && !state.stagedSamplePath) {
      if (state.samples.length > 0) {
        const s = state.samples[0];
        stageSample(s.path, `/api/sample-image?path=${encodeURIComponent(s.path)}`, `${s.zoom} / ${s.cls} / ${s.name}`);
      } else {
        alert("Please drop or select a histopathology image first.");
        return;
      }
    }

    const fd = new FormData();
    fd.append("model_key", $("model-select").value);
    if (state.stagedFile) fd.append("file", state.stagedFile);
    if (state.stagedSamplePath) fd.append("sample_path", state.stagedSamplePath);

    const minAnimDelay = new Promise((r) => setTimeout(r, 1250));
    startScanTheater();

    try {
      const [res] = await Promise.all([fetch("/api/analyze", { method: "POST", body: fd }), minAnimDelay]);
      const data = await res.json();
      if (!res.ok || data.error) throw new Error(data.error || "Inference failed");
      state.lastResult = data;
      stopScanTheater();
      renderAnalysisResult(data);
    } catch (err) {
      stopScanTheater();
      alert(`Analysis Error: ${err.message}`);
    }
  });

  function renderAnalysisResult(data) {
    const p = data.prediction;
    $("results-section").classList.remove("hidden");

    const riskPill = $("res-risk-tier");
    riskPill.textContent = p.risk_tier;
    riskPill.style.color = p.color;
    riskPill.style.background = `${p.color}20`;
    $("res-banner").style.borderColor = `${p.color}66`;

    $("res-runtime").textContent = `${data.inference_ms} ms · ${data.device.split(" ")[0]}`;
    $("res-dim").textContent = `${data.image_size.width} × ${data.image_size.height} px`;
    $("res-label").textContent = p.label;
    $("res-label").style.color = p.color;
    $("res-note").textContent = p.note;
    $("res-model-used").textContent = `${data.model.name}`;

    // Circular confidence arc animation
    const arc = $("res-gauge-arc");
    const circ = 314.16;
    const pct = Math.max(0, Math.min(100, p.confidence));
    arc.style.stroke = p.color;
    arc.style.strokeDashoffset = circ;
    requestAnimationFrame(() => {
      arc.style.strokeDashoffset = circ * (1 - pct / 100);
    });
    $("res-conf-num").textContent = `${pct.toFixed(1)}%`;

    // Preview + 4x4 Spatial Attention Heatmap
    $("res-preview-img").src = data.preview_url;
    const salGrid = $("saliency-grid");
    salGrid.innerHTML = "";
    if (data.spatial_weights && data.spatial_weights.length === 16) {
      $("heatmap-controls").classList.remove("hidden");
      $("spatial-subtitle").textContent = "4×4 Dual-Scale Cross-Attention Saliency";
      const maxW = Math.max(...data.spatial_weights, 1e-6);
      data.spatial_weights.forEach((w) => {
        const norm = w / maxW;
        const cell = document.createElement("div");
        cell.className = "saliency-cell";
        cell.style.background = `rgba(34, 211, 238, ${(0.06 + norm * 0.42).toFixed(3)})`;
        cell.textContent = `${(w * 100).toFixed(1)}%`;
        salGrid.appendChild(cell);
      });
      salGrid.style.opacity = $("toggle-saliency").checked ? "1" : "0";
    } else {
      $("heatmap-controls").classList.add("hidden");
      $("spatial-subtitle").textContent = "Analyzed Histopathology Field";
    }

    // Gating Weights (Dual-Scale 20X/40X or Tri-Branch)
    const branchWrap = $("branch-bars-wrap");
    if (data.branch_weights && data.branch_weights.wide_20x !== undefined) {
      branchWrap.classList.remove("hidden");
      branchWrap.innerHTML = `
        <div class="ood-lbl">Dual-Scale Gate Contribution</div>
        <div class="prob-item"><span>20X Wide Overview</span><div class="prob-track"><div class="prob-fill" style="width:${data.branch_weights.wide_20x}%;background:#22d3ee"></div></div><span class="prob-pct">${data.branch_weights.wide_20x}%</span></div>
        <div class="prob-item"><span>40X High-Res Quadrants</span><div class="prob-track"><div class="prob-fill" style="width:${data.branch_weights.quad_40x}%;background:#ff3b6b"></div></div><span class="prob-pct">${data.branch_weights.quad_40x}%</span></div>
      `;
    } else if (data.branch_weights) {
      branchWrap.classList.remove("hidden");
      branchWrap.innerHTML = `
        <div class="ood-lbl">Tri-Branch Gating Contribution</div>
        <div class="prob-item"><span>Frozen ViT (Phikon-A)</span><div class="prob-track"><div class="prob-fill" style="width:${data.branch_weights.frozen_vit}%;background:#22d3ee"></div></div><span class="prob-pct">${data.branch_weights.frozen_vit}%</span></div>
        <div class="prob-item"><span>Tuned ViT (Phikon-B)</span><div class="prob-track"><div class="prob-fill" style="width:${data.branch_weights.tuned_vit}%;background:#ff3b6b"></div></div><span class="prob-pct">${data.branch_weights.tuned_vit}%</span></div>
        <div class="prob-item"><span>TileCNN Morphology</span><div class="prob-track"><div class="prob-fill" style="width:${data.branch_weights.tile_cnn}%;background:#38bdf8"></div></div><span class="prob-pct">${data.branch_weights.tile_cnn}%</span></div>
      `;
    } else {
      branchWrap.classList.add("hidden");
    }

    // 512-D OutlierRadiusGate
    const oodBadge = $("ood-badge");
    const oodFill = $("ood-bar-fill");
    if (data.ood_info) {
      const o = data.ood_info;
      oodBadge.textContent = o.is_outlier ? "OUTLIER FLAGGED" : "IN-CLUSTER VERIFIED";
      oodBadge.classList.toggle("warn", o.is_outlier);
      $("ood-closest-cls").textContent = o.closest_label;
      $("ood-dist-text").textContent = `d = ${o.min_dist} / R = ${o.cluster_radius}`;
      const barPct = Math.min(100, (o.ratio_pct / 150) * 100);
      oodFill.style.width = `${barPct}%`;
      oodFill.style.background = o.is_outlier
        ? "linear-gradient(90deg, #f59e0b, #ff3b6b)"
        : "linear-gradient(90deg, #10d9a0, #22d3ee)";
      $("ood-caption").textContent = o.is_outlier
        ? "Cosine distance exceeds learned 2.5-sigma manifold boundary — review for stain artifact, tissue fold, or rare border morphology."
        : "Embedding falls cleanly within the learned S⁵¹¹ class manifold boundary.";
    } else {
      oodBadge.textContent = "N/A FOR MODEL";
      oodBadge.classList.remove("warn");
      $("ood-closest-cls").textContent = p.label;
      $("ood-dist-text").textContent = "Standard Softmax";
      oodFill.style.width = "0%";
      $("ood-caption").textContent = "Hypersphere OOD Gate is active on Models 112, 111, and 110.";
    }

    // Class Probabilities
    const list = $("prob-bars-list");
    list.innerHTML = "";
    data.probs.forEach((item, idx) => {
      const row = document.createElement("div");
      row.className = "prob-item";
      row.innerHTML = `
        <div class="prob-name">
          <span class="sample-dot" style="background:${item.color}"></span>
          <span>${item.label}</span>
        </div>
        <div class="prob-track"><div class="prob-fill" style="background:${item.color};width:0%"></div></div>
        <div class="prob-pct">${item.prob.toFixed(2)}%</div>
      `;
      list.appendChild(row);
      setTimeout(() => {
        row.querySelector(".prob-fill").style.width = `${Math.min(100, item.prob)}%`;
      }, 60 + idx * 45);
    });

    $("results-section").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  $("toggle-saliency").addEventListener("change", (e) => {
    $("saliency-grid").style.opacity = e.target.checked ? "1" : "0";
  });

  $("btn-export-json").addEventListener("click", () => {
    if (!state.lastResult) return;
    const clone = { ...state.lastResult };
    delete clone.preview_url;
    const blob = new Blob([JSON.stringify(clone, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `oscc_${clone.prediction.cls}_report.json`;
    a.click();
  });

  $("btn-send-to-wsi").addEventListener("click", () => {
    switchView("wsi");
    if (state.stagedName) {
      $("wsi-drop-label").innerHTML = `Staged from Analyzer: <strong class="text-cyan">${state.stagedName}</strong> (click to override)`;
    }
  });

  // ---------------------------------------------------------------------------
  // WSI Grid Scanner
  // ---------------------------------------------------------------------------
  const wsiDrop = $("wsi-dropzone");
  const wsiInput = $("wsi-file-input");

  wsiDrop.addEventListener("click", () => wsiInput.click());
  wsiInput.addEventListener("change", () => {
    if (wsiInput.files && wsiInput.files[0]) {
      state.wsiFile = wsiInput.files[0];
      $("wsi-drop-label").innerHTML = `Selected WSI: <strong class="text-cyan">${state.wsiFile.name}</strong>`;
    }
  });
  ["dragenter", "dragover"].forEach((evt) =>
    wsiDrop.addEventListener(evt, (e) => { e.preventDefault(); wsiDrop.classList.add("dragover"); })
  );
  ["dragleave", "drop"].forEach((evt) =>
    wsiDrop.addEventListener(evt, (e) => { e.preventDefault(); wsiDrop.classList.remove("dragover"); })
  );
  wsiDrop.addEventListener("drop", (e) => {
    if (e.dataTransfer?.files?.length) {
      state.wsiFile = e.dataTransfer.files[0];
      $("wsi-drop-label").innerHTML = `Selected WSI: <strong class="text-cyan">${state.wsiFile.name}</strong>`;
    }
  });

  $("btn-wsi-scan").addEventListener("click", async () => {
    const useFile = state.wsiFile || state.stagedFile;
    if (!useFile && !state.stagedSamplePath) {
      alert("Please select or drop a large WSI / histopathology image first.");
      return;
    }

    const fd = new FormData();
    fd.append("model_key", $("wsi-model-select").value);
    fd.append("grid_size", $("wsi-grid-select").value);
    fd.append("skip_blank", $("wsi-skip-blank").checked ? "true" : "false");
    if (useFile) fd.append("file", useFile);
    else fd.append("sample_path", state.stagedSamplePath);

    $("wsi-results").classList.add("hidden");
    $("wsi-loader").classList.remove("hidden");
    $("btn-wsi-scan").disabled = true;

    try {
      const res = await fetch("/api/wsi/scan", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok || data.error) throw new Error(data.error || "WSI scan failed");
      $("wsi-loader").classList.add("hidden");
      $("btn-wsi-scan").disabled = false;
      renderWSIResults(data);
    } catch (err) {
      $("wsi-loader").classList.add("hidden");
      $("btn-wsi-scan").disabled = false;
      alert(`WSI Scanner Error: ${err.message}`);
    }
  });

  function renderWSIResults(data) {
    $("wsi-results").classList.remove("hidden");
    $("wsi-verdict-title").textContent = data.slide_verdict;
    $("wsi-verdict-title").style.color = data.slide_color;
    $("wsi-verdict-pill").style.color = data.slide_color;

    $("wsi-kpis").innerHTML = `
      <div class="stat-chip"><span class="stat-k">Grid</span><span class="stat-v">${data.grid_size}×${data.grid_size}</span></div>
      <div class="stat-chip"><span class="stat-k">Tissue Tiles</span><span class="stat-v">${data.tissue_tiles_scanned}/${data.total_tiles}</span></div>
      <div class="stat-chip"><span class="stat-k">Outliers</span><span class="stat-v">${data.outlier_count}</span></div>
      <div class="stat-chip"><span class="stat-k">Time</span><span class="stat-v">${data.inference_ms} ms</span></div>
    `;

    $("wsi-preview-img").src = data.preview_url;
    const overlay = $("wsi-grid-overlay");
    overlay.innerHTML = "";
    overlay.style.opacity = $("wsi-overlay-toggle").checked ? "1" : "0";

    data.tiles.forEach((tile) => {
      const cell = document.createElement("div");
      cell.className = "wsi-cell";
      cell.style.left = `${tile.nx * 100}%`;
      cell.style.top = `${tile.ny * 100}%`;
      cell.style.width = `${tile.nw * 100}%`;
      cell.style.height = `${tile.nh * 100}%`;
      cell.style.background = tile.skipped_bg ? "rgba(100,116,139,0.12)" : `${tile.color}38`;
      cell.innerHTML = `<span class="wsi-cell-tag">${tile.short.slice(0, 6)} · ${tile.confidence}%</span>`;

      cell.addEventListener("click", () => {
        document.querySelectorAll(".wsi-cell").forEach((c) => c.classList.remove("selected"));
        cell.classList.add("selected");
        $("wsi-tile-inspector").innerHTML = `
          <div class="ood-row">
            <div><span class="ood-lbl">Region (Row ${tile.row + 1}, Col ${tile.col + 1})</span><strong style="color:${tile.color}">${tile.label}</strong></div>
            <div class="text-right"><span class="ood-lbl">Confidence</span><strong>${tile.confidence}%</strong></div>
          </div>
          <p class="muted">Pixel Box: [${tile.px_box.join(", ")}] ${tile.min_dist !== null ? `· 512-D dist = ${tile.min_dist}` : ""} ${tile.is_outlier ? "· ⚠️ Outlier" : ""}</p>
          <div class="prob-bars-list">
            ${tile.top3.map((t) => `<div class="prob-item"><span>${t.short}</span><div class="prob-track"><div class="prob-fill" style="width:${t.prob}%;background:${tile.color}"></div></div><span class="prob-pct">${t.prob}%</span></div>`).join("")}
          </div>
        `;
      });
      overlay.appendChild(cell);
    });

    const sumWrap = $("wsi-summary-bars");
    sumWrap.innerHTML = "";
    if (data.clinical_staging) {
      const cs = data.clinical_staging;
      const stageCard = document.createElement("div");
      stageCard.className = "prob-item";
      stageCard.style.cssText = "display:block;padding:10px 12px;margin-bottom:10px;border-radius:10px;background:rgba(15,23,42,0.55);border:1px solid rgba(56,189,248,0.22);";
      stageCard.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
          <strong style="color:${cs.slide_color};font-size:0.95rem;">Clinical Decision: ${cs.clinical_stage}</strong>
          <span class="muted" style="font-size:0.8rem;">S_invasive = ${cs.S_invasive}</span>
        </div>
        <div class="muted" style="font-size:0.82rem;line-height:1.4;">
          Cohesive (P_C): <strong>${cs.P_C}%</strong> &nbsp;·&nbsp;
          Non-Cohesive (P_NC): <strong>${cs.P_NC}%</strong> &nbsp;·&nbsp;
          Dispersed (P_D): <strong>${cs.P_D}%</strong>
        </div>
      `;
      sumWrap.appendChild(stageCard);
    }
    data.summary.forEach((s) => {
      const row = document.createElement("div");
      row.className = "prob-item";
      row.innerHTML = `
        <div class="prob-name"><span class="sample-dot" style="background:${s.color}"></span><span>${s.short} (${s.count})</span></div>
        <div class="prob-track"><div class="prob-fill" style="width:${s.pct}%;background:${s.color}"></div></div>
        <div class="prob-pct">${s.pct}%</div>
      `;
      sumWrap.appendChild(row);
    });
  }

  $("wsi-overlay-toggle").addEventListener("change", (e) => {
    $("wsi-grid-overlay").style.opacity = e.target.checked ? "1" : "0";
  });

  // ---------------------------------------------------------------------------
  // Architecture Benchmark Table & Taxonomy Cards
  // ---------------------------------------------------------------------------
  function renderArchitectureTable() {
    const tbody = document.querySelector("#arch-table tbody");
    tbody.innerHTML = "";
    state.models.forEach((m) => {
      const tr = document.createElement("tr");
      if (m.id === "122" || m.id === "112") tr.className = "row-flagship";
      tr.innerHTML = `
        <td><strong>${m.name}</strong></td>
        <td>${m.zoom}</td>
        <td>${m.num_classes} Classes</td>
        <td><code>${m.acc}</code></td>
        <td><code>${m.f1}</code></td>
        <td>${m.paradigm}</td>
      `;
      tbody.appendChild(tr);
    });
  }

  function renderTaxonomyCards() {
    const wrap = $("taxonomy-cards");
    wrap.innerHTML = "";
    state.classes.forEach((c) => {
      const card = document.createElement("div");
      card.className = "glass-subtile tax-card";
      card.style.borderLeft = `3px solid ${c.color}`;
      card.innerHTML = `
        <span class="risk-pill" style="color:${c.color};background:${c.color}20">${c.risk_tier}</span>
        <h4>${c.label}</h4>
        <p>${c.note}</p>
      `;
      wrap.appendChild(card);
    });
  }

  initBioCanvas();
  loadInitialState();
})();
