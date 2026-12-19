/* RxnForge — Desktop Workbench & Interactive 3D Pose Studio */
(() => {
  "use strict";

  const VIEW_TITLES = {
    dashboard: "Dashboard & Projects",
    pipeline: "Pipeline Studio (Stages 1–5)",
    pose3d: "3D Pose Studio — Interactive Molecular Visualizer",
    results: "Results & Analytics",
    reports: "Reports & Export",
  };

  const OVERLAY_COLORS = ["#e879f9", "#f59e0b", "#fb7185", "#a78bfa"];
  const INTERACTION_COLORS = {
    HBond: "#facc15",
    SaltBridge: "#f97316",
    PiStacking: "#a855f7",
    PiCation: "#a855f7",
    HalogenBond: "#06b6d4",
    Hydrophobic: "#64748b",
  };

  const ENGINE_FALLBACK = {
    unidock_vina: {
      engine_id: "unidock_vina",
      short_label: "Vina",
      display_name: "Uni-Dock (Vina)",
      score_unit: "kcal/mol",
      is_kcal_energy: true,
      uses_gpu: true,
      default_reward_min: -6.0,
      default_reward_max: -12.0,
    },
    unidock_vinardo: {
      engine_id: "unidock_vinardo",
      short_label: "Vinardo",
      display_name: "Uni-Dock (Vinardo)",
      score_unit: "kcal/mol",
      is_kcal_energy: true,
      uses_gpu: true,
      default_reward_min: -6.0,
      default_reward_max: -12.0,
    },
    unidock_ad4: {
      engine_id: "unidock_ad4",
      short_label: "AD4",
      display_name: "Uni-Dock (AD4)",
      score_unit: "kcal/mol",
      is_kcal_energy: true,
      uses_gpu: true,
      default_reward_min: -6.0,
      default_reward_max: -14.0,
    },
    plants_chemplp: {
      engine_id: "plants_chemplp",
      short_label: "PLANTS",
      display_name: "PLANTS (CHEMPLP)",
      score_unit: "score",
      is_kcal_energy: false,
      uses_gpu: false,
      default_reward_min: -60.0,
      default_reward_max: -120.0,
    },
    openeye_fred: {
      engine_id: "openeye_fred",
      short_label: "FRED",
      display_name: "OpenEye FRED",
      score_unit: "score",
      is_kcal_energy: false,
      uses_gpu: false,
      default_reward_min: -6.0,
      default_reward_max: -15.0,
    },
  };

  const ENGINE_ALIASES = {
    vina: "unidock_vina",
    vinardo: "unidock_vinardo",
    ad4: "unidock_ad4",
    plants: "plants_chemplp",
    fred: "openeye_fred",
  };

  function canonEngineId(raw) {
    const k = String(raw || "unidock_vina").trim().toLowerCase();
    return ENGINE_ALIASES[k] || (ENGINE_FALLBACK[k] ? k : "unidock_vina");
  }

  function getEngineMeta(raw) {
    const cid = canonEngineId(raw);
    const live = (state.dockingEngines || []).find((e) => e.engine_id === cid);
    return live || ENGINE_FALLBACK[cid] || ENGINE_FALLBACK.unidock_vina;
  }

  function engineShortLabel(raw) {
    return getEngineMeta(raw).short_label || raw;
  }

  function engineUnitSuffix(raw) {
    const m = getEngineMeta(raw);
    return m.score_unit === "kcal/mol" ? " kcal/mol" : "";
  }

  const state = {
    activeView: "dashboard",
    activeStageTab: 1,
    projectDir: "",
    projectData: null,
    projects: [],
    hardware: null,
    dockingEngines: [],
    unsaved: false,
    smiStatus: null,
    stage3Checkpoint: null,
    inspectedPdb: null,
    catalog: null,
    selectedMolId: null,
    engine: "unidock_vina",
    mode: 1,
    poseViewMode: "3d",
    i2dReqSeq: 0,
    figuresManifest: null,
    activeContacts: null,
    overlays: new Set(),
    sortCol: "consensus_rank",
    sortAsc: true,
    ws: null,
    wsConnected: false,
    logSeq: 0,
    pollTimer: null,
    runnerRunning: false,
    // 3Dmol persistent scene state (receptor & crystal ref loaded ONCE)
    scene: {
      viewer: null,
      loadedProjectDir: null,
      receptorModel: null,
      refModel: null,
      receptorSurface: null,
      boxShapes: [],
      pocketLabels: [],
      interactionShapes: [],
      interactionLabels: [],
      activeHitModel: null,
      overlayModels: new Map(),
      poseCache: new Map(),
      contactsCache: new Map(),
      whiteBg: false,
      spinning: false,
    },
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function escHtml(v) {
    return String(v ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtNum(v, d = 2) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return Number(v).toFixed(d);
  }

  function toast(msg, kind = "info") {
    const box = $("#toast-container");
    const el = document.createElement("div");
    el.className = `toast toast-${kind}`;
    el.textContent = msg;
    box.appendChild(el);
    setTimeout(() => el.remove(), 4200);
  }

  async function apiJson(url, opts = {}) {
    const res = await fetch(url, opts);
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const j = await res.json();
        detail = j.detail || detail;
      } catch {
        /* ignore */
      }
      throw new Error(detail);
    }
    return res.json();
  }

  async function apiText(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.text();
  }

  // ------------------------------------------------------------------
  // Navigation & Theme
  // ------------------------------------------------------------------
  function switchView(viewName) {
    state.activeView = viewName;
    $$(".nav-item").forEach((b) =>
      b.classList.toggle("active", b.dataset.view === viewName)
    );
    $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${viewName}`));
    $("#topbar-title").textContent = VIEW_TITLES[viewName] || "RxnForge";

    if (viewName === "pose3d") {
      setTimeout(() => {
        ensure3DSceneLoaded();
        if (state.scene.viewer) state.scene.viewer.resize();
      }, 40);
    } else if (viewName === "dashboard") {
      refreshProjects(false);
      if (state.projectDir && state.projectData) {
        renderDashboardOverview(state.projectData);
      }
      refreshHardware();
    }
  }

  function showPipelineError(msg) {
    const banner = $("#pipeline-error-banner");
    const txt = $("#pipeline-error-text");
    if (banner && txt) {
      txt.textContent = String(msg || "Unknown error");
      banner.classList.remove("hidden");
    }
    appendConsoleLines([`[ERROR] ${msg}`]);
    toast(String(msg), "err");
  }

  function clearPipelineError() {
    const banner = $("#pipeline-error-banner");
    if (banner) banner.classList.add("hidden");
  }

  function appendConsoleLines(lines) {
    if (!lines || !lines.length) return;
    const term = $("#log-terminal");
    if (!term) return;
    const placeholders = [
      "Waiting for project log stream...",
      "No log entries yet.",
    ];
    if (placeholders.includes(term.textContent.trim())) {
      term.textContent = "";
    }
    term.textContent += (term.textContent ? "\n" : "") + lines.join("\n");
    const auto = $("#chk-log-autoscroll");
    if (!auto || auto.checked) {
      term.scrollTop = term.scrollHeight;
    }
  }

  function setUnsaved(flag) {
    state.unsaved = Boolean(flag);
    const badge = $("#unsaved-badge");
    if (badge) badge.classList.toggle("hidden", !state.unsaved);
  }

  function renderStage3CheckpointUi() {
    const ckpt = state.stage3Checkpoint;
    const stages = state.projectData?.state?.stages || {};
    const s3Status = stages["3"]?.status || "pending";
    const targetSteps =
      Number($("#s3-num_steps")?.value || 0) ||
      ckpt?.target_steps ||
      state.projectData?.config?.stage3?.num_steps ||
      0;

    const pill = $("#ready-ckpt");
    if (pill) {
      if (ckpt && ckpt.exists && s3Status !== "completed") {
        const stepStr = ckpt.step != null ? ckpt.step.toLocaleString() : "?";
        const tgtStr = targetSteps ? targetSteps.toLocaleString() : "?";
        pill.classList.remove("hidden");
        pill.className = "ready-pill pill-ok";
        pill.textContent = `✓ Stage 3 Checkpoint: Step ${stepStr} / ${tgtStr}`;
        const metricsNote =
          ckpt.metrics_last_step != null && ckpt.step != null && ckpt.metrics_last_step > ckpt.step
            ? ` (latest logged metric: Step ${ckpt.metrics_last_step})`
            : "";
        pill.title = `Saved checkpoint at Step ${stepStr}/${tgtStr}${metricsNote} — click to open Stage 3`;
      } else {
        pill.classList.add("hidden");
      }
    }

    const banner = $("#s3-checkpoint-banner");
    if (banner) {
      if (ckpt && ckpt.exists) {
        const stepStr = ckpt.step != null ? ckpt.step.toLocaleString() : "?";
        const tgtStr = targetSteps ? targetSteps.toLocaleString() : "?";
        const sizeStr = ckpt.size_mb != null ? `${ckpt.size_mb} MB` : "";
        const metricsExtra =
          ckpt.metrics_last_step != null && ckpt.step != null && ckpt.metrics_last_step > ckpt.step
            ? ` · Latest logged metric: Step ${ckpt.metrics_last_step.toLocaleString()}`
            : "";
        $("#s3-ckpt-title").textContent =
          s3Status === "completed"
            ? `✓ Completed Stage 3 Checkpoint: Step ${stepStr} / ${tgtStr}`
            : `✓ Resumable Stage 3 Checkpoint: Step ${stepStr} / ${tgtStr}`;
        $("#s3-ckpt-detail").textContent =
          `${ckpt.path || "checkpoints/latest.ckpt"}${sizeStr ? " (" + sizeStr + ")" : ""}${metricsExtra}`;
        banner.classList.remove("hidden");
        const finBtn = $("#btn-finish-from-ckpt");
        if (finBtn) finBtn.disabled = Boolean(state.runnerRunning);
      } else {
        banner.classList.add("hidden");
      }
    }
  }

  function updateRunButtonLabels() {
    if (state.runnerRunning) return;
    const fullBtn = $("#btn-run-full");
    const stageBtn = $("#btn-run-active-stage");
    const resBtn = $("#btn-run-resume");
    if (fullBtn) fullBtn.textContent = "▶ Run Full Pipeline (Stages 1 → 5)";
    if (stageBtn) stageBtn.textContent = `▶ Run Stage ${state.activeStageTab} Only`;

    const stages = state.projectData?.state?.stages || {};
    const doneCount = [1, 2, 3, 4, 5].filter(
      (i) => stages[String(i)]?.status === "completed"
    ).length;
    const nextStage = state.projectData?.state?.next_stage;
    const ckpt = state.stage3Checkpoint;
    const hasS3Ckpt = Boolean(ckpt && ckpt.exists && stages["3"]?.status !== "completed");
    const targetSteps =
      Number($("#s3-num_steps")?.value || 0) ||
      ckpt?.target_steps ||
      state.projectData?.config?.stage3?.num_steps ||
      0;

    if (resBtn) {
      const canResume = (doneCount > 0 || hasS3Ckpt) && nextStage != null;
      resBtn.disabled = !canResume;
      if (canResume && nextStage === 3 && hasS3Ckpt && ckpt.step != null) {
        const tgtTxt = targetSteps ? ` → ${targetSteps}` : "";
        resBtn.textContent = `↻ Resume Stage 3 (Step ${ckpt.step}${tgtTxt}) + Stages 4–5`;
        resBtn.title = `Continue Stage 3 in-place from Step ${ckpt.step} checkpoint, then run Stages 4 & 5`;
      } else if (canResume) {
        resBtn.textContent = `↻ Resume from Stage ${nextStage}`;
        resBtn.title = `Continue from Stage ${nextStage}`;
      } else {
        resBtn.textContent = "↻ Resume from Next Pending Stage";
        resBtn.title =
          doneCount === 0
            ? "Complete at least one stage before resuming"
            : "All 5 stages are already completed";
      }
    }
    renderStage3CheckpointUi();
  }

  function switchStageTab(stageNum) {
    state.activeStageTab = Number(stageNum);
    $$(".tab-btn").forEach((b) =>
      b.classList.toggle("active", Number(b.dataset.stageTab) === state.activeStageTab)
    );
    $$(".stage-pane").forEach((p) =>
      p.classList.toggle("active", p.id === `stage-pane-${state.activeStageTab}`)
    );
    updateRunButtonLabels();
  }

  function toggleTheme() {
    const html = document.documentElement;
    const isDark = html.getAttribute("data-theme") !== "light";
    html.setAttribute("data-theme", isDark ? "light" : "dark");
    $("#btn-theme-toggle").textContent = isDark ? "◑ Dark Mode" : "◐ Light Mode";
  }

  // ------------------------------------------------------------------
  // Hardware Telemetry & Preflight
  // ------------------------------------------------------------------
  async function refreshHardware() {
    try {
      const q = state.projectDir
        ? `?project_dir=${encodeURIComponent(state.projectDir)}`
        : "";
      const hw = await apiJson(`/api/hardware${q}`);
      state.hardware = hw;
      $("#tele-cpu").textContent = `${hw.cpu_cores} cores`;
      $("#tele-ram").textContent = `${hw.ram_available_gb}/${hw.ram_total_gb} GB`;
      const gpuShort = hw.gpu_name
        ? hw.gpu_name.replace(/NVIDIA GeForce /i, "").replace(/ Laptop GPU/i, "")
        : "CPU only";
      $("#tele-gpu").textContent = gpuShort;
      $("#tele-vram").textContent = hw.gpu_vram_total_mb
        ? `${hw.gpu_vram_free_mb}/${hw.gpu_vram_total_mb} MB`
        : "N/A";
      const mountLbl = hw.disk_mount_label || "Local Disk";
      const teleDisk = $("#tele-disk");
      if (teleDisk) {
        teleDisk.textContent =
          mountLbl !== "Local Disk"
            ? `${hw.disk_free_gb} GB (${mountLbl})`
            : `${hw.disk_free_gb} GB free`;
        teleDisk.title = `${mountLbl}: ${hw.disk_free_gb} / ${hw.disk_total_gb} GB free (${hw.disk_checked_path || ""})`;
      }
      updateReadinessChecklist();
    } catch {
      /* ignore transient */
    }
  }

  function updateReadinessChecklist() {
    const pdbPill = $("#ready-pdb");
    const smiPill = $("#ready-smi");
    const presetPill = $("#ready-preset");
    const diskPill = $("#ready-disk");
    if (!pdbPill) return;

    const pdbVal = ($("#s1-pdb_id")?.value || "").trim().toUpperCase();
    const s1Cfg = state.projectData?.config?.stage1 || {};
    const s1Val = state.projectData?.stage1_validation || {};
    const inspected = state.inspectedPdb && state.inspectedPdb.pdb_id === pdbVal;
    const chains = inspected
      ? $$("input[name='insp-chain']:checked").map((x) => x.value)
      : s1Cfg.selected_chains || [];
    const refRes = inspected
      ? ($("input[name='insp-ref']:checked")?.value || "").split(":")[1] || ""
      : s1Cfg.ref_ligand_resname || s1Val.ref_ligand || "";

    if (!pdbVal || pdbVal.length !== 4) {
      pdbPill.className = "ready-pill pill-fail";
      pdbPill.textContent = "✗ Target PDB: Enter 4-char ID";
    } else if (inspected || chains.length > 0 || s1Val.pdb_id === pdbVal) {
      const chTxt = chains.length ? `Chain ${chains.join(",")}` : "Auto chain";
      const ligTxt = refRes ? ` · ${refRes}` : "";
      pdbPill.className = "ready-pill pill-ok";
      pdbPill.textContent = `✓ ${pdbVal} · ${chTxt}${ligTxt}`;
    } else {
      pdbPill.className = "ready-pill pill-warn";
      pdbPill.textContent = `⚠ ${pdbVal} · Click Fetch & Inspect`;
    }

    const smiPath = ($("#s2-block_smi_path")?.value || "").trim();
    const smi = state.smiStatus;
    if (!smiPath) {
      smiPill.className = "ready-pill pill-fail";
      smiPill.textContent = "✗ Building Blocks: Path empty";
    } else if (smi && smi.raw_input === smiPath) {
      if (!smi.exists || !smi.valid) {
        smiPill.className = "ready-pill pill-fail";
        smiPill.textContent = "✗ Building Blocks: File not found";
      } else if (smi.is_demo_5k) {
        smiPill.className = "ready-pill pill-warn";
        smiPill.textContent = `⚠ Demo 5k catalog (${smi.line_count.toLocaleString()})`;
      } else {
        smiPill.className = "ready-pill pill-ok";
        smiPill.textContent = `✓ Custom catalog (${smi.line_count.toLocaleString()} blocks)`;
      }
    } else if (smiPath.includes("example_5k.smi")) {
      smiPill.className = "ready-pill pill-warn";
      smiPill.textContent = "⚠ Demo 5k catalog (unverified)";
    } else {
      smiPill.className = "ready-pill pill-muted";
      smiPill.textContent = "Building Blocks: Click Verify";
    }

    const steps = Number($("#s3-num_steps")?.value || 0);
    let presetName = `Custom (${steps} steps)`;
    if (steps === 20) presetName = "Quick Smoke Test";
    else if (steps === 1000) presetName = "Balanced Standard";
    else if (steps >= 2500) presetName = "Publication Thorough";
    presetPill.className = "ready-pill pill-ok";
    presetPill.textContent = `Preset: ${presetName}`;

    const diskFree = state.hardware?.disk_free_gb;
    const diskMount = state.hardware?.disk_mount_label || "Local Disk";
    if (diskFree == null) {
      diskPill.className = "ready-pill pill-muted";
      diskPill.textContent = "Disk: —";
    } else if (diskFree < 10.0) {
      diskPill.className = "ready-pill pill-warn";
      diskPill.textContent = `⚠ ${diskMount}: ${diskFree} GB free (<10 GB)`;
    } else {
      diskPill.className = "ready-pill pill-ok";
      diskPill.textContent = `✓ ${diskMount}: ${diskFree} GB free`;
    }
    diskPill.title = state.hardware?.disk_checked_path || "";
    renderStage3CheckpointUi();
  }

  async function verifySmiFile(silent = false) {
    const smiPath = ($("#s2-block_smi_path")?.value || "").trim();
    const badge = $("#smi-catalog-badge");
    const status = $("#smi-verify-status");
    if (!smiPath) {
      state.smiStatus = { raw_input: "", exists: false, valid: false };
      if (badge) {
        badge.className = "status-pill pill-fail";
        badge.textContent = "Missing Path";
      }
      if (status) status.textContent = "Enter a building-block .smi path.";
      updateReadinessChecklist();
      return null;
    }
    try {
      const res = await apiJson("/api/stage2/verify-smi", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ block_smi_path: smiPath }),
      });
      state.smiStatus = { ...res, raw_input: smiPath };
      if (badge) {
        badge.className = !res.valid
          ? "status-pill pill-fail"
          : res.is_demo_5k
            ? "status-pill pill-warn"
            : "status-pill pill-ok";
        badge.textContent = res.catalog_label;
      }
      if (status) {
        status.textContent = res.valid
          ? `Verified: ${res.resolved_path} (${res.valid_sample_count}/${res.sample_checked} sample SMILES valid)`
          : `Error: ${res.error || "Invalid .smi catalog"}`;
      }
      updateReadinessChecklist();
      if (!silent) {
        toast(res.valid ? `Verified: ${res.catalog_label}` : res.error, res.valid ? "ok" : "err");
      }
      return res;
    } catch (err) {
      if (!silent) showPipelineError(`Catalog verification failed: ${err.message}`);
      return null;
    }
  }

  async function loadPreflight() {
    const panel = $("#preflight-panel");
    panel.classList.remove("hidden");
    $("#preflight-summary").textContent = "Running 22-tool diagnostic check...";
    try {
      const q = state.projectDir
        ? `?project_dir=${encodeURIComponent(state.projectDir)}`
        : "";
      const data = await apiJson(`/api/preflight${q}`);
      $("#preflight-summary").textContent = `${data.passed} / ${data.total} checks passed.`;
      const tbody = $("#preflight-tbody");
      tbody.innerHTML = data.checks
        .map((c) => {
          const badge = c.installed
            ? `<span class="status-pill pill-ok">PASS</span>`
            : c.level === "required"
              ? `<span class="status-pill pill-fail">FAIL</span>`
              : `<span class="status-pill pill-warn">WARN</span>`;
          return `<tr>
            <td><strong>${escHtml(c.name)}</strong></td>
            <td>${escHtml(c.level)}</td>
            <td>${badge}</td>
            <td>${escHtml(c.detail)}</td>
            <td class="muted">${escHtml(c.install_hint)}</td>
          </tr>`;
        })
        .join("");
    } catch (err) {
      toast(`Preflight failed: ${err.message}`, "err");
    }
  }

  // ------------------------------------------------------------------
  // Projects & Dashboard (Workspace + External Drive Registry)
  // ------------------------------------------------------------------
  function reset3DSceneForProjectSwitch() {
    const sc = state.scene;
    sc.loadedProjectDir = null;
    sc.poseCache.clear();
    sc.contactsCache.clear();
    sc.overlayModels.clear();
    sc.boxShapes = [];
    sc.pocketLabels = [];
    sc.interactionShapes = [];
    sc.interactionLabels = [];
    sc.receptorModel = null;
    sc.refModel = null;
    sc.receptorSurface = null;
    sc.activeHitModel = null;
    if (sc.viewer) {
      try {
        sc.viewer.removeAllModels();
        sc.viewer.removeAllSurfaces();
        sc.viewer.removeAllShapes();
        sc.viewer.removeAllLabels();
        sc.viewer.render();
      } catch {
        /* ignore */
      }
    }
  }

  async function refreshProjects(autoSelect = false) {
    try {
      const data = await apiJson("/api/projects");
      state.projects = data.projects || [];
      const extCount = state.projects.filter((p) => p.is_external).length;
      $("#runs-root-label").textContent = extCount
        ? `Workspace (${data.runs_root}) + ${extCount} external project${extCount > 1 ? "s" : ""}`
        : `Workspace runs folder: ${data.runs_root}`;
      renderProjectsGrid();

      if (autoSelect && !state.projectDir && state.projects.length > 0) {
        const lastActive = data.last_active_project;
        const mountedLast = lastActive
          ? state.projects.find(
              (p) => p.project_dir === lastActive && p.mounted !== false
            )
          : null;
        const best =
          mountedLast ||
          state.projects.find((p) => p.mounted !== false && p.has_stage5) ||
          state.projects.find((p) => p.mounted !== false);
        if (best) {
          await loadProject(best.project_dir);
        }
      }
    } catch (err) {
      toast(`Could not scan projects: ${err.message}`, "err");
    }
  }

  async function removeRecentProject(projectDir) {
    try {
      await apiJson("/api/projects/remove-recent", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ project_dir: projectDir }),
      });
      toast("Removed from recent list (no files on disk were deleted).", "info");
      await refreshProjects(false);
    } catch (err) {
      toast(`Could not remove recent entry: ${err.message}`, "err");
    }
  }

  function renderProjectsGrid() {
    const grid = $("#projects-grid");
    if (!state.projects.length) {
      grid.innerHTML = `<div class="empty-state">No projects found yet. Create one above, browse an external folder, or click Quick Smoke Test!</div>`;
      return;
    }
    grid.innerHTML = state.projects
      .map((p) => {
        const mounted = p.mounted !== false;
        const pct = Math.round(((p.completed_stages || 0) / 5) * 100);
        const activeCls = p.project_dir === state.projectDir ? "active-tile" : "";
        const unmountedCls = mounted ? "" : "is-unmounted";
        const locBadge = !mounted
          ? `<span class="proj-loc-pill unmounted" title="${escHtml(p.project_dir)}">Unmounted</span>`
          : p.is_external
            ? `<span class="proj-loc-pill ext" title="${escHtml(p.project_dir)}">External · ${escHtml(p.parent_hint || "")}</span>`
            : `<span class="proj-loc-pill" title="${escHtml(p.project_dir)}">Workspace</span>`;
        const removeBtn = p.is_external
          ? `<button class="btn-unlist-proj" data-unlist="${escHtml(p.project_dir)}" type="button" title="Remove from Recent list (does not delete files)">×</button>`
          : "";
        const s3Ckpt = p.stage3_checkpoint;
        const ckptHint =
          s3Ckpt && s3Ckpt.exists && p.stages?.["3"]?.status !== "completed" && s3Ckpt.step != null
            ? ` · S3 ckpt ${s3Ckpt.step}/${s3Ckpt.target_steps || "?"}`
            : "";
        const statusTxt = !mounted
          ? "Drive offline — reconnect drive to open"
          : p.is_running
            ? `${p.completed_stages}/5 stages · Running…${ckptHint}`
            : `${p.completed_stages}/5 stages · ${p.has_docx ? "DOCX ready" : p.has_stage5 ? "3D poses ready" : "In progress"}${ckptHint}`;
        return `<div class="project-tile ${activeCls} ${unmountedCls}" data-proj="${escHtml(p.project_dir)}" data-mounted="${mounted ? "1" : "0"}" title="${escHtml(p.project_dir)}">
          <div class="project-tile-top">
            <span class="project-tile-name">${escHtml(p.name)}</span>
            <div class="project-tile-badges">
              ${locBadge}
              <span class="status-pill ${p.has_stage5 ? "pill-ok" : "pill-muted"}">${escHtml(p.pdb_id || "—")}</span>
              ${removeBtn}
            </div>
          </div>
          <div class="progress-bar"><div class="progress-fill" style="width:${pct}%"></div></div>
          <div class="muted small">${escHtml(statusTxt)}</div>
        </div>`;
      })
      .join("");

    $$(".btn-unlist-proj").forEach((btn) =>
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        removeRecentProject(btn.dataset.unlist);
      })
    );

    $$(".project-tile").forEach((el) =>
      el.addEventListener("click", () => {
        if (el.dataset.mounted !== "1") {
          toast(
            `External drive is not mounted: ${el.dataset.proj}. Reconnect the drive or click × to unlist.`,
            "info"
          );
          return;
        }
        loadProject(el.dataset.proj);
      })
    );
  }

  async function loadProject(projectDir) {
    const prevDir = state.projectDir;
    try {
      const data = await apiJson(
        `/api/projects/load?project_dir=${encodeURIComponent(projectDir)}`
      );
      const switched = prevDir !== data.project_dir;
      state.projectDir = data.project_dir;
      state.projectData = data;
      state.stage3Checkpoint = data.stage3_checkpoint || null;
      state.catalog = null;
      state.selectedMolId = null;
      state.activeContacts = null;
      state.inspectedPdb = null;
      state.logSeq = 0;
      state.overlays.clear();
      clearPipelineError();
      setUnsaved(false);
      $("#pdb-inspector-results")?.classList.add("hidden");
      $("#chembl-verify-status")?.classList.add("hidden");
      if (switched) {
        reset3DSceneForProjectSwitch();
        const term = $("#log-terminal");
        if (term) term.textContent = "Loading project log stream...";
      }

      $("#sidebar-project-name").textContent = data.project_dir.split("/").pop();
      $("#sidebar-project-pdb").textContent = `Target: ${data.config?.stage1?.pdb_id || "—"}`;
      $("#dash-active-path").textContent = data.project_dir;

      await refreshProjects(false);
      renderDashboardOverview(data);
      populateConfigForm(data.config);
      updateRunButtonLabels();
      refreshHardware();
      verifySmiFile(true);
      updateReadinessChecklist();
      renderLiveConvergence(data.training_metrics || []);
      renderResultsView(data);
      updateDownloadButtons(data.artifacts || {});
      updateRunnerUi(data.runner);
      connectLogWebSocket(data.project_dir);
      startHttpLogPolling();

      if (data.artifacts?.has_pose_catalog) {
        await loadPoseCatalog(data.project_dir);
      } else {
        $("#nav-pose-count").textContent = "0";
        $("#pose-hit-list").innerHTML = `<div class="empty-state">Complete Stage 5 to inspect 3D docked poses.</div>`;
        $("#pane-2d-canvas").innerHTML = `<div class="empty-state">Complete Stage 5 to display 2D interaction diagrams.</div>`;
      }
      await loadFiguresManifest(data.project_dir);

      if (state.activeView === "pose3d") {
        await ensure3DSceneLoaded();
      }
    } catch (err) {
      toast(`Failed to load project: ${err.message}`, "err");
    }
  }

  function renderDashboardOverview(data) {
    const pdb = data.config?.stage1?.pdb_id || "—";
    const rmsd = data.stage1_validation?.rmsd_angstrom;
    const consensus = data.consensus_docking || [];
    const hits = consensus.filter((r) => !r.is_reference);
    const bestScore = hits.length
      ? Math.min(
          ...hits.map((r) =>
            Number(r.primary_score ?? r.vina_kcal ?? 999)
          )
        )
      : null;
    const pbPass = consensus.filter((r) => r.posebusters_pass === true).length;

    $("#kpi-pdb").textContent = pdb;
    $("#kpi-rmsd").textContent = rmsd != null ? `${fmtNum(rmsd, 2)} Å` : "—";
    $("#kpi-vina").textContent =
      bestScore != null && bestScore < 500 ? `${fmtNum(bestScore, 2)}` : "—";
    $("#kpi-pb").textContent = consensus.length ? `${pbPass}/${consensus.length}` : "—";

    const stages = data.state?.stages || {};
    const stepper = $("#stage-stepper");
    stepper.innerHTML = [1, 2, 3, 4, 5]
      .map((i) => {
        const s = stages[String(i)] || { name: `Stage ${i}`, status: "pending", summary: {} };
        const st = s.status || "pending";
        const pillCls =
          st === "completed"
            ? "pill-ok"
            : st === "in_progress"
              ? "pill-run"
              : st === "failed"
                ? "pill-fail"
                : "pill-muted";
        const summaryPairs = Object.entries(s.summary || {})
          .slice(0, 2)
          .map(([k, v]) => `${k.replace(/_/g, " ")}: ${v}`)
          .join(" · ");
        return `<div class="stage-card" data-jump-stage="${i}">
          <div class="stage-card-head">
            <span class="stage-num">STAGE ${i}</span>
            <span class="status-pill ${pillCls}">${escHtml(st)}</span>
          </div>
          <div class="stage-name">${escHtml(s.name)}</div>
          <div class="stage-meta">${escHtml(summaryPairs || "Not yet executed")}</div>
        </div>`;
      })
      .join("");

    $$(".stage-card").forEach((el) =>
      el.addEventListener("click", () => {
        switchStageTab(el.dataset.jumpStage);
        switchView("pipeline");
      })
    );
  }

  // ------------------------------------------------------------------
  // Pipeline Studio Form Binding & Stage 1 PDB Inspector
  // ------------------------------------------------------------------
  function setVal(id, val) {
    const el = $(`#${id}`);
    if (!el || val === undefined || val === null) return;
    if (el.type === "checkbox") el.checked = Boolean(val);
    else el.value = String(val);
  }

  async function refreshDockingEngines() {
    try {
      const res = await apiJson("/api/docking/engines");
      state.dockingEngines = res.engines || [];
      renderDockingEngineStatus();
    } catch {
      /* non-fatal */
    }
  }

  function renderDockingEngineStatus() {
    const engines = state.dockingEngines || [];
    const primary = canonEngineId($("#cfg-primary_engine")?.value || "unidock_vina");
    const strip = $("#docking-engine-pills");
    if (strip && engines.length) {
      strip.innerHTML = engines
        .map((e) => {
          const active = e.engine_id === primary ? "active" : "";
          const availCls = e.ready ? "" : "unavailable";
          const hw = e.uses_gpu ? "GPU" : "CPU";
          const badge = e.ready
            ? `<span class="eng-avail-tag ok">✓ Ready</span>`
            : `<span class="eng-avail-tag miss">✗ Missing</span>`;
          const tip = e.ready
            ? `${e.display_name} (${e.version || "ready"})`
            : `${e.display_name}: ${e.missing_hint || "Not installed"}`;
          return `<button type="button" class="engine-pill-btn ${active} ${availCls}" data-pick-engine="${escHtml(e.engine_id)}" title="${escHtml(tip)}">
            <span class="engine-hw-badge">${hw}</span>
            <span>${escHtml(e.short_label)}</span>
            ${badge}
          </button>`;
        })
        .join("");

      $$(".engine-pill-btn").forEach((btn) =>
        btn.addEventListener("click", () => {
          const eid = btn.dataset.pickEngine;
          const sel = $("#cfg-primary_engine");
          if (sel && eid) {
            sel.value = eid;
            syncDockingEngineUI(true);
            setUnsaved(true);
          }
        })
      );
    }

    // Update Stage 5 availability tags
    engines.forEach((e) => {
      const tag = document.querySelector(`.eng-avail-tag[data-avail-for="${e.engine_id}"]`);
      if (tag) {
        tag.textContent = e.ready ? "Ready" : "Missing";
        tag.className = `eng-avail-tag ${e.ready ? "ok" : "miss"}`;
        tag.title = e.ready ? e.version || "Available" : e.missing_hint || "Not found";
      }
    });
  }

  function syncDockingEngineUI(autoAdjustRewardWindow = false) {
    const primary = canonEngineId($("#cfg-primary_engine")?.value || "unidock_vina");
    const meta = getEngineMeta(primary);

    // Update pill active highlight
    $$(".engine-pill-btn").forEach((btn) =>
      btn.classList.toggle("active", btn.dataset.pickEngine === primary)
    );

    // Update Stage 3 reward window label
    const rwLbl = $("#s3-reward-window-label");
    if (rwLbl) {
      rwLbl.textContent = `Reward Window (${meta.short_label}: min → max ${meta.score_unit})`;
    }

    // Auto-update Stage 3 reward window & Stage 5 primary inclusion when user switches engine
    if (autoAdjustRewardWindow) {
      setVal("s3-vina_min_kcal", meta.default_reward_min);
      setVal("s3-vina_max_kcal", meta.default_reward_max);
      const primChk = $(`#s5-eng-${primary}`);
      if (primChk) primChk.checked = true;
      toast(
        `Primary engine set to ${meta.display_name}. Stage 3 reward window adjusted to [${meta.default_reward_min}, ${meta.default_reward_max}].`,
        "info"
      );
    }

    const s5Checked = $$("input[name='s5-consensus-eng']:checked").map((x) => x.value);
    const showPlants = primary === "plants_chemplp" || s5Checked.includes("plants_chemplp");
    const showFred = primary === "openeye_fred" || s5Checked.includes("openeye_fred");
    $("#dock-plants-opts")?.classList.toggle("hidden", !showPlants);
    $("#dock-fred-opts")?.classList.toggle("hidden", !showFred);
  }

  function populateConfigForm(cfg) {
    if (!cfg) return;
    setVal("cfg-num_workers", cfg.num_workers);
    setVal("cfg-max_gpu_memory_mb", cfg.max_gpu_memory_mb);
    setVal("cfg-standalone_gpu_memory_mb", cfg.standalone_gpu_memory_mb);
    setVal("cfg-seed", cfg.seed);
    setVal("cfg-ligand_ph", cfg.ligand_ph);
    setVal("cfg-protonate_ligands", cfg.protonate_ligands);

    const dk = cfg.docking || {};
    const primEid = canonEngineId(dk.primary_engine || "unidock_vina");
    setVal("cfg-primary_engine", primEid);
    setVal("dock-plants_scoring", dk.plants_scoring || "chemplp");
    setVal("dock-plants_stage3_speed", dk.plants_stage3_speed || "speed4");
    setVal("dock-plants_stage5_speed", dk.plants_stage5_speed || "speed1");
    setVal("dock-plants_binary", dk.plants_binary || "");
    setVal("dock-fred_stage3_resolution", dk.fred_stage3_resolution || "Standard");
    setVal("dock-fred_stage5_resolution", dk.fred_stage5_resolution || "High");
    setVal("dock-fred_stage3_max_confs", dk.fred_stage3_max_confs ?? 50);
    setVal("dock-fred_stage5_max_confs", dk.fred_stage5_max_confs ?? 200);
    setVal("dock-openeye_oedu_path", dk.openeye_oedu_path || "");

    const s1 = cfg.stage1 || {};
    setVal("s1-pdb_id", s1.pdb_id);
    setVal("s1-ph", s1.ph);
    setVal("s1-box_padding", s1.box_padding);
    setVal("s1-box_min_size", s1.box_min_size);
    setVal("s1-box_max_size", s1.box_max_size);
    setVal("s1-redock_search_mode", s1.redock_search_mode);
    setVal("s1-redock_num_modes", s1.redock_num_modes);

    const s2 = cfg.stage2 || {};
    setVal("s2-block_smi_path", s2.block_smi_path);
    setVal("s2-template_set", s2.template_set);
    setVal("s2-min_reactions", s2.min_reactions);
    setVal("s2-max_reactions", s2.max_reactions);
    setVal("s2-min_synthons", s2.min_synthons);
    setVal("s2-max_synthons", s2.max_synthons);
    setVal("s2-synthon_max_atoms", s2.synthon_max_atoms);

    const s3 = cfg.stage3 || {};
    setVal("s3-num_steps", s3.num_steps);
    setVal("s3-batch_size", s3.batch_size);
    setVal("s3-num_replay", s3.num_replay);
    setVal("s3-search_mode", s3.search_mode);
    setVal("s3-num_samples", s3.num_samples);
    setVal("s3-vina_min_kcal", s3.vina_min_kcal);
    setVal("s3-vina_max_kcal", s3.vina_max_kcal);
    setVal("s3-docking_weight", s3.docking_weight);
    setVal("s3-qed_weight", s3.qed_weight);
    setVal("s3-moo_scalarization", s3.moo_scalarization);
    setVal("s3-beta", s3.beta);
    setVal("s3-max_heavy_atoms", s3.max_heavy_atoms);
    setVal("s3-checkpoint_every", s3.checkpoint_every ?? 100);
    setVal(
      "s3-resume_from_checkpoint",
      s3.resume_from_checkpoint !== undefined ? Boolean(s3.resume_from_checkpoint) : true
    );

    const s4 = cfg.stage4 || {};
    setVal("s4-min_qed", s4.min_qed);
    setVal("s4-min_ligand_efficiency", s4.min_ligand_efficiency);
    setVal("s4-max_lipinski_violations", s4.max_lipinski_violations);
    setVal("s4-cluster_tanimoto_cutoff", s4.cluster_tanimoto_cutoff);
    setVal("s4-top_n_candidates", s4.top_n_candidates);
    const derivedMode =
      s4.novelty_source_mode ||
      (s4.novelty_source === "local_file"
        ? "local_file"
        : s4.novelty_source === "skip"
          ? "skip"
          : "auto");
    setVal("s4-novelty_source_mode", derivedMode);
    setVal("s4-novelty_uniprot_id", s4.novelty_uniprot_id || "");
    setVal("s4-novelty_chembl_ids", s4.novelty_chembl_ids || s4.chembl_target_id || "");
    setVal("s4-novelty_include_complexes", Boolean(s4.novelty_include_complexes));
    setVal("s4-chembl_min_pchembl", s4.chembl_min_pchembl ?? 6.0);
    setVal("s4-known_actives_path", s4.known_actives_path || "");
    setVal("s4-max_known_tanimoto", s4.max_known_tanimoto);
    setVal("s4-novelty_mode", s4.novelty_mode);
    setVal("s4-use_pains", s4.use_pains);
    setVal("s4-use_brenk", s4.use_brenk);
    setVal("s4-use_nih", s4.use_nih);
    setVal("s4-apply_veber", s4.apply_veber);
    setVal("s4-run_aizynthfinder", s4.run_aizynthfinder);
    syncNoveltySourceUI();
    $("#admet-uploaded-label").textContent = s4.admet_external_csv
      ? `Linked: ${s4.admet_external_csv.split("/").pop()}`
      : "No external CSV linked";

    const s5 = cfg.stage5 || {};
    setVal("s5-redock_search_mode", s5.redock_search_mode);
    setVal("s5-redock_num_modes", s5.redock_num_modes);
    setVal("s5-interaction_backend", s5.interaction_backend);
    setVal("s5-num_top_leads", s5.num_top_leads);
    setVal("s5-gnina_mode", s5.gnina_mode);
    setVal("s5-run_vinardo", s5.run_vinardo);
    setVal("s5-run_gnina", s5.run_gnina);
    setVal("s5-run_posebusters", s5.run_posebusters);
    setVal("s5-filter_posebusters_fail", s5.filter_posebusters_fail);

    // Populate Stage 5 consensus engine checkboxes
    const consList =
      Array.isArray(s5.consensus_engines) && s5.consensus_engines.length
        ? s5.consensus_engines.map(canonEngineId)
        : s5.run_vinardo !== false
          ? [primEid, ...(primEid === "unidock_vinardo" ? [] : ["unidock_vinardo"])]
          : [primEid];
    $$("input[name='s5-consensus-eng']").forEach((chk) => {
      chk.checked = consList.includes(chk.value);
    });
    syncDockingEngineUI(false);
  }

  function collectConfigFromForm() {
    const base = structuredClone(state.projectData?.config || {});
    base.num_workers = Number($("#cfg-num_workers").value);
    base.max_gpu_memory_mb = Number($("#cfg-max_gpu_memory_mb").value);
    base.standalone_gpu_memory_mb = Number($("#cfg-standalone_gpu_memory_mb").value);
    base.seed = Number($("#cfg-seed").value);
    base.ligand_ph = Number($("#cfg-ligand_ph").value);
    base.protonate_ligands = $("#cfg-protonate_ligands").checked;

    base.docking = base.docking || {};
    const primEid = canonEngineId($("#cfg-primary_engine")?.value || "unidock_vina");
    base.docking.primary_engine = primEid;
    base.docking.plants_scoring = $("#dock-plants_scoring")?.value || "chemplp";
    base.docking.plants_stage3_speed = $("#dock-plants_stage3_speed")?.value || "speed4";
    base.docking.plants_stage5_speed = $("#dock-plants_stage5_speed")?.value || "speed1";
    base.docking.plants_binary = ($("#dock-plants_binary")?.value || "").trim() || null;
    base.docking.fred_stage3_resolution =
      $("#dock-fred_stage3_resolution")?.value || "Standard";
    base.docking.fred_stage5_resolution =
      $("#dock-fred_stage5_resolution")?.value || "High";
    base.docking.fred_stage3_max_confs = Number(
      $("#dock-fred_stage3_max_confs")?.value || 50
    );
    base.docking.fred_stage5_max_confs = Number(
      $("#dock-fred_stage5_max_confs")?.value || 200
    );
    base.docking.openeye_oedu_path =
      ($("#dock-openeye_oedu_path")?.value || "").trim() || null;

    base.stage1.pdb_id = ($("#s1-pdb_id").value || "1KE6").trim().toUpperCase();
    base.stage1.ph = Number($("#s1-ph").value);
    base.stage1.box_padding = Number($("#s1-box_padding").value);
    base.stage1.box_min_size = Number($("#s1-box_min_size").value);
    base.stage1.box_max_size = Number($("#s1-box_max_size").value);
    base.stage1.redock_search_mode = $("#s1-redock_search_mode").value;
    base.stage1.redock_num_modes = Number($("#s1-redock_num_modes").value);

    // Apply PDB inspector selections if visible
    if (!$("#pdb-inspector-results").classList.contains("hidden")) {
      const chains = $$("input[name='insp-chain']:checked").map((x) => x.value);
      if (chains.length) base.stage1.selected_chains = chains;
      const refSel = $("input[name='insp-ref']:checked");
      if (refSel && refSel.value) {
        const [ch, resn, resseq] = refSel.value.split(":");
        base.stage1.ref_ligand_chain = ch;
        base.stage1.ref_ligand_resname = resn;
        base.stage1.ref_ligand_resseq = Number(resseq);
      }
      base.stage1.keep_metals_cofactors = $$("input[name='insp-metal']:checked").map(
        (x) => x.value
      );
      base.stage1.keep_waters = $$("input[name='insp-water']:checked").map(
        (x) => x.value
      );
    }

    base.stage2.block_smi_path = $("#s2-block_smi_path").value.trim();
    base.stage2.template_set = $("#s2-template_set").value;
    base.stage2.min_reactions = Number($("#s2-min_reactions").value);
    base.stage2.max_reactions = Number($("#s2-max_reactions").value);
    base.stage2.min_synthons = Number($("#s2-min_synthons").value);
    base.stage2.max_synthons = Number($("#s2-max_synthons").value);
    base.stage2.synthon_max_atoms = Number($("#s2-synthon_max_atoms").value);

    base.stage3.num_steps = Number($("#s3-num_steps").value);
    base.stage3.batch_size = Number($("#s3-batch_size").value);
    base.stage3.num_replay = Number($("#s3-num_replay").value);
    base.stage3.search_mode = $("#s3-search_mode").value;
    base.stage3.num_samples = Number($("#s3-num_samples").value);
    base.stage3.vina_min_kcal = Number($("#s3-vina_min_kcal").value);
    base.stage3.vina_max_kcal = Number($("#s3-vina_max_kcal").value);
    base.stage3.docking_weight = Number($("#s3-docking_weight").value);
    base.stage3.qed_weight = Number($("#s3-qed_weight").value);
    base.stage3.moo_scalarization = $("#s3-moo_scalarization").value;
    base.stage3.beta = $("#s3-beta").value.trim();
    base.stage3.max_heavy_atoms = Number($("#s3-max_heavy_atoms").value);
    base.stage3.checkpoint_every = Number($("#s3-checkpoint_every")?.value || 100);
    base.stage3.resume_from_checkpoint = Boolean($("#s3-resume_from_checkpoint")?.checked);

    base.stage4.min_qed = Number($("#s4-min_qed").value);
    base.stage4.min_ligand_efficiency = Number($("#s4-min_ligand_efficiency").value);
    base.stage4.max_lipinski_violations = Number($("#s4-max_lipinski_violations").value);
    base.stage4.cluster_tanimoto_cutoff = Number($("#s4-cluster_tanimoto_cutoff").value);
    base.stage4.top_n_candidates = Number($("#s4-top_n_candidates").value);
    const novMode = $("#s4-novelty_source_mode")?.value || "auto";
    base.stage4.novelty_source_mode = novMode;
    base.stage4.novelty_source =
      novMode === "local_file" ? "local_file" : novMode === "skip" ? "skip" : "chembl_auto";
    base.stage4.novelty_uniprot_id =
      ($("#s4-novelty_uniprot_id")?.value || "").trim().toUpperCase() || null;
    base.stage4.novelty_chembl_ids =
      ($("#s4-novelty_chembl_ids")?.value || "").trim().toUpperCase() || null;
    base.stage4.novelty_include_complexes = Boolean(
      $("#s4-novelty_include_complexes")?.checked
    );
    base.stage4.chembl_min_pchembl = Number($("#s4-chembl_min_pchembl")?.value || 6.0);
    base.stage4.known_actives_path =
      ($("#s4-known_actives_path")?.value || "").trim() || null;
    base.stage4.max_known_tanimoto = Number($("#s4-max_known_tanimoto").value);
    base.stage4.novelty_mode = $("#s4-novelty_mode").value;
    base.stage4.use_pains = $("#s4-use_pains").checked;
    base.stage4.use_brenk = $("#s4-use_brenk").checked;
    base.stage4.use_nih = $("#s4-use_nih").checked;
    base.stage4.apply_veber = $("#s4-apply_veber").checked;
    base.stage4.run_aizynthfinder = $("#s4-run_aizynthfinder").checked;

    base.stage5.redock_search_mode = $("#s5-redock_search_mode").value;
    base.stage5.redock_num_modes = Number($("#s5-redock_num_modes").value);
    base.stage5.interaction_backend = $("#s5-interaction_backend").value;
    base.stage5.num_top_leads = Number($("#s5-num_top_leads").value);
    base.stage5.gnina_mode = $("#s5-gnina_mode").value;
    base.stage5.run_vinardo = $("#s5-run_vinardo").checked;
    base.stage5.run_gnina = $("#s5-run_gnina").checked;
    base.stage5.run_posebusters = $("#s5-run_posebusters").checked;
    base.stage5.filter_posebusters_fail = $("#s5-filter_posebusters_fail").checked;
    const checkedEngines = $$("input[name='s5-consensus-eng']:checked").map((x) => x.value);
    const orderedEngines = [primEid, ...checkedEngines.filter((x) => x !== primEid)];
    base.stage5.consensus_engines = orderedEngines;
    base.stage5.run_vinardo = orderedEngines.includes("unidock_vinardo");

    return base;
  }

  async function saveCurrentConfig(silent = false) {
    if (!state.projectDir) {
      showPipelineError("Create or open a project first before saving.");
      return false;
    }
    try {
      const cfg = collectConfigFromForm();
      const res = await apiJson("/api/projects/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ project_dir: state.projectDir, config: cfg }),
      });
      state.projectData.config = res.config;
      populateConfigForm(res.config);
      setUnsaved(false);
      clearPipelineError();
      updateReadinessChecklist();
      if (!silent) toast("Saved run_config.yaml successfully.", "ok");
      return true;
    } catch (err) {
      showPipelineError(`Config validation error: ${err.message}`);
      return false;
    }
  }

  function applyPresetToForm(preset) {
    if (!state.projectData?.config) return;
    const c = structuredClone(state.projectData.config);
    if (preset === "smoke_test") {
      c.stage1.redock_search_mode = "balance";
      c.stage1.redock_num_modes = 5;
      c.stage2.max_reactions = 2;
      c.stage3.num_steps = 20;
      c.stage3.batch_size = 16;
      c.stage3.num_replay = 16;
      c.stage3.checkpoint_every = 20;
      c.stage3.search_mode = "fast";
      c.stage3.num_samples = 80;
      c.stage4.min_qed = 0.35;
      c.stage4.min_ligand_efficiency = 0.15;
      c.stage4.top_n_candidates = 10;
      c.stage5.redock_search_mode = "balance";
      c.stage5.redock_num_modes = 9;
    } else if (preset === "thorough") {
      c.stage1.redock_search_mode = "detail";
      c.stage1.redock_num_modes = 9;
      c.stage2.max_reactions = 3;
      c.stage3.num_steps = 2500;
      c.stage3.batch_size = 32;
      c.stage3.num_replay = 32;
      c.stage3.checkpoint_every = 100;
      c.stage3.search_mode = "balance";
      c.stage3.num_samples = 10000;
      c.stage4.min_qed = 0.5;
      c.stage4.min_ligand_efficiency = 0.25;
      c.stage4.top_n_candidates = 50;
      c.stage5.redock_search_mode = "detail";
      c.stage5.redock_num_modes = 9;
    } else {
      c.stage1.redock_search_mode = "detail";
      c.stage1.redock_num_modes = 9;
      c.stage2.max_reactions = 2;
      c.stage3.num_steps = 1000;
      c.stage3.batch_size = 32;
      c.stage3.num_replay = 32;
      c.stage3.checkpoint_every = 100;
      c.stage3.search_mode = "fast";
      c.stage3.num_samples = 5000;
      c.stage4.min_qed = 0.5;
      c.stage4.min_ligand_efficiency = 0.25;
      c.stage4.top_n_candidates = 30;
      c.stage5.redock_search_mode = "detail";
      c.stage5.redock_num_modes = 9;
    }
    state.projectData.config = c;
    populateConfigForm(c);
    setUnsaved(true);
    updateReadinessChecklist();
    toast(`Applied "${preset}" preset (auto-saved when you click Run).`, "info");
  }

  async function inspectPdb() {
    const pid = ($("#s1-pdb_id").value || "").trim().toUpperCase();
    if (pid.length !== 4) {
      showPipelineError("Enter a valid 4-character RCSB PDB ID (e.g., 6G37).");
      return;
    }
    clearPipelineError();
    const btn = $("#btn-inspect-pdb");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "⏳ Fetching...";
    }
    toast(`Fetching RCSB metadata & structure for ${pid}...`, "info");
    try {
      const data = await apiJson("/api/stage1/inspect-pdb", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pdb_id: pid, project_dir: state.projectDir || null }),
      });
      state.inspectedPdb = data;
      const m = data.metadata || {};
      const resStr = m.resolution ? `${m.resolution} Å` : "N/A";
      const uni = (m.uniprot_ids || []).join(", ") || "N/A";
      $("#pdb-meta-banner").innerHTML = `<strong>${escHtml(data.pdb_id)}</strong> — ${escHtml(m.title || "Untitled structure")}<br><span class="muted">Method: ${escHtml(m.method || "—")} · Resolution: ${escHtml(resStr)} · UniProt: ${escHtml(uni)}</span>`;

      const c2uMulti = m.chains_to_uniprots || {};
      const c2uSingle = m.chains_to_uniprot || {};
      $("#pdb-chains-list").innerHTML = (data.chains || [])
        .map((c, i) => {
          const ups = c2uMulti[c.chain_id] || (c2uSingle[c.chain_id] ? [c2uSingle[c.chain_id]] : []);
          const upTag = ups.length ? ` · UniProt: ${escHtml(ups.join(", "))}` : "";
          return `<label><input type="checkbox" name="insp-chain" value="${escHtml(c.chain_id)}" ${i === 0 ? "checked" : ""}/> Chain <strong>${escHtml(c.chain_id)}</strong> (${c.residue_count} res, ${c.atom_count} atoms${upTag})</label>`;
        })
        .join("");

      $("#pdb-ligands-list").innerHTML = (data.ligands || []).length
        ? data.ligands
            .map(
              (l, i) =>
                `<label><input type="radio" name="insp-ref" value="${escHtml(l.key)}" ${i === 0 ? "checked" : ""}/> <strong>${escHtml(l.resname)}</strong> (${escHtml(l.chain_id)}:${l.resseq}, ${l.heavy_atom_count} heavy atoms)</label>`
            )
            .join("")
        : `<div class="muted small">No organic ligands detected (apo structure).</div>`;

      const metals = (data.metals_cofactors || []).map(
        (x) =>
          `<label><input type="checkbox" name="insp-metal" value="${escHtml(x.key)}"/> [Metal/Cof] ${escHtml(x.key)}</label>`
      );
      const waters = (data.pocket_waters || []).slice(0, 8).map(
        (w) =>
          `<label><input type="checkbox" name="insp-water" value="${escHtml(w.key)}"/> [HOH] ${escHtml(w.key)} (${w.min_dist} Å)</label>`
      );
      $("#pdb-extras-list").innerHTML =
        metals.concat(waters).join("") || `<div class="muted small">None within pocket.</div>`;

      $("#pdb-inspector-results").classList.remove("hidden");
      setUnsaved(true);
      updateReadinessChecklist();
      toast(`Inspected ${pid} successfully.`, "ok");
    } catch (err) {
      showPipelineError(`PDB inspection failed for ${pid}: ${err.message}`);
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "🔍 Fetch & Inspect PDB";
      }
    }
  }

  function syncNoveltySourceUI() {
    const mode = $("#s4-novelty_source_mode")?.value || "auto";
    $("#s4-uniprot-wrap")?.classList.toggle("hidden", mode !== "uniprot");
    $("#s4-chembl-wrap")?.classList.toggle("hidden", mode !== "chembl");
    $("#s4-local-wrap")?.classList.toggle("hidden", mode !== "local_file");
    $("#s4-complex-wrap")?.classList.toggle(
      "hidden",
      mode !== "auto" && mode !== "uniprot"
    );
    $("#s4-pchembl-wrap")?.classList.toggle(
      "hidden",
      mode === "local_file" || mode === "skip"
    );
    const btn = $("#btn-verify-chembl");
    if (btn) btn.classList.toggle("hidden", mode === "local_file" || mode === "skip");
  }

  async function verifyChemblTarget() {
    const box = $("#chembl-verify-status");
    const btn = $("#btn-verify-chembl");
    const mode = $("#s4-novelty_source_mode")?.value || "auto";
    const pcut = Number($("#s4-chembl_min_pchembl")?.value || 6.0);
    const checkedChains = $$('input[name="insp-chain"]:checked').map((x) => x.value);
    const fallbackChains = state.projectData?.config?.stage1?.selected_chains || [];
    const payload = {
      project_dir: state.projectDir || null,
      mode,
      uniprot_id: ($("#s4-novelty_uniprot_id")?.value || "").trim().toUpperCase() || null,
      chembl_ids: ($("#s4-novelty_chembl_ids")?.value || "").trim().toUpperCase() || null,
      include_complexes: Boolean($("#s4-novelty_include_complexes")?.checked),
      pchembl_cutoff: pcut,
      pdb_id: ($("#s1-pdb_id")?.value || "").trim().toUpperCase() || null,
      selected_chains: checkedChains.length ? checkedChains : fallbackChains,
    };

    if (btn) {
      btn.disabled = true;
      btn.textContent = "⏳ Verifying...";
    }
    if (box) {
      box.className = "chembl-verify-status mt-8";
      box.textContent = "Querying ChEMBL REST API…";
    }
    try {
      const res = await apiJson("/api/stage4/verify-chembl", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const targets = res.resolved_targets || [];
      const totalRec = Number(res.total_activity_records || 0);
      if (targets.length && totalRec > 0) {
        const primary = targets[0];
        const summaryLine =
          targets.length === 1
            ? `✓ <strong>${escHtml(primary.chembl_id)}</strong> · ${escHtml(
                primary.pref_name || "Target"
              )} (${escHtml(primary.organism || "—")}) · <strong>${totalRec.toLocaleString()}</strong> activity records (pChEMBL >= ${pcut.toFixed(1)})`
            : `✓ Resolved <strong>${targets.length} ChEMBL targets</strong> · <strong>${totalRec.toLocaleString()}</strong> total activity records (pChEMBL >= ${pcut.toFixed(1)})`;
        const chips =
          targets.length > 1
            ? `<div>${targets
                .map(
                  (t) =>
                    `<span class="chembl-target-chip"><strong>${escHtml(
                      t.chembl_id
                    )}</strong> · ${escHtml(t.pref_name || "")} (${escHtml(
                      t.target_type || ""
                    )}) · ${Number(t.active_count || 0).toLocaleString()} records</span>`
                )
                .join("")}</div>`
            : "";
        if (box) {
          box.className = "chembl-verify-status ok mt-8";
          box.innerHTML = summaryLine + chips;
        }
        toast(`Verified ${primary.chembl_id} (${totalRec.toLocaleString()} activity records).`, "ok");
      } else {
        const warnMsg =
          res.warning ||
          `0 activity records found (pChEMBL >= ${pcut.toFixed(1)}). Try Manual UniProt ID or Manual ChEMBL Target ID(s).`;
        if (box) {
          box.className = "chembl-verify-status warn mt-8";
          box.innerHTML = `⚠ ${escHtml(warnMsg)}`;
        }
        toast("ChEMBL verification returned 0 activity records.", "info");
      }
    } catch (err) {
      if (box) {
        box.className = "chembl-verify-status err mt-8";
        box.textContent = `✗ Verification failed: ${err.message}`;
      }
      toast(`ChEMBL verify error: ${err.message}`, "err");
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "✓ Verify ChEMBL Target";
      }
    }
  }

  // ------------------------------------------------------------------
  // Pipeline Runner, Dual Log Stream (WebSocket + 1.5s HTTP Polling Fallback)
  // ------------------------------------------------------------------
  function updateRunnerUi(runner) {
    if (!runner) return;
    const wasRunning = state.runnerRunning;
    state.runnerRunning = Boolean(runner.running);
    const pill = $("#runner-global-pill");
    const cancelBtn = $("#btn-cancel-run");
    const runBtns = [
      $("#btn-run-full"),
      $("#btn-run-resume"),
      $("#btn-run-active-stage"),
      $("#btn-finish-from-ckpt"),
    ];

    if (runner.running) {
      pill.className = "status-pill pill-run";
      pill.textContent = `● Running (${runner.mode}${runner.stage ? " S" + runner.stage : ""})`;
      $("#console-status-line").textContent =
        `Active PID ${runner.pid} · started ${runner.started_at}`;
      cancelBtn.disabled = false;
      cancelBtn.textContent = "■ Stop Run";
      runBtns.forEach((b) => {
        if (b) b.disabled = true;
      });
    } else {
      const wasPaused =
        Boolean(runner.was_cancelled) &&
        [0, 130, -15, 143].includes(Number(runner.returncode));
      pill.className =
        runner.returncode === 0
          ? "status-pill pill-ok"
          : wasPaused
            ? "status-pill pill-warn"
            : runner.returncode != null
              ? "status-pill pill-fail"
              : "status-pill pill-muted";
      pill.textContent =
        runner.returncode === 0
          ? "● Completed"
          : wasPaused
            ? "● Paused (Checkpoint Saved)"
            : runner.returncode != null
              ? `● Failed (exit ${runner.returncode})`
              : "● Idle";
      $("#console-status-line").textContent =
        runner.returncode === 0
          ? `Last run completed cleanly at ${runner.finished_at || "now"}.`
          : wasPaused
            ? `Paused cleanly at ${runner.finished_at || "now"} — saved checkpoint ready to resume.`
            : runner.returncode != null
              ? `Last run exited with code ${runner.returncode}.`
              : "Ready to run pipeline stages.";
      cancelBtn.disabled = true;
      cancelBtn.textContent = "■ Stop Run";
      runBtns.forEach((b) => {
        if (b) b.disabled = false;
      });
      updateRunButtonLabels();
      if (wasRunning && wasPaused) {
        clearPipelineError();
        toast("Pipeline paused cleanly — checkpoint saved and ready to resume.", "info");
      } else if (wasRunning && runner.returncode != null && runner.returncode !== 0) {
        showPipelineError(
          runner.last_error ||
            `Pipeline exited with non-zero code ${runner.returncode}. Inspect console output below.`
        );
      }
      if (wasRunning && state.projectDir) {
        loadProject(state.projectDir);
        refreshProjects(false);
      }
    }
  }

  function applyLogPayload(msg, isInit = false) {
    if (isInit) {
      const term = $("#log-terminal");
      if (term) {
        term.textContent =
          msg.lines && msg.lines.length
            ? msg.lines.join("\n")
            : "No log entries yet.";
        term.scrollTop = term.scrollHeight;
      }
      if (typeof msg.next_since === "number") state.logSeq = msg.next_since;
    } else if (msg.lines && msg.lines.length) {
      if (typeof msg.next_since === "number") {
        if (msg.next_since <= state.logSeq) {
          // Already received via the other channel (WS vs HTTP poll)
        } else {
          state.logSeq = msg.next_since;
          appendConsoleLines(msg.lines);
        }
      } else {
        appendConsoleLines(msg.lines);
      }
    }
    if (msg.stage3_checkpoint) {
      state.stage3Checkpoint = msg.stage3_checkpoint;
      renderStage3CheckpointUi();
      if (!state.runnerRunning) updateRunButtonLabels();
    }
    if (msg.runner) updateRunnerUi(msg.runner);
    if (msg.stages && state.projectData?.state) {
      state.projectData.state.stages = msg.stages;
      renderDashboardOverview(state.projectData);
      updateRunButtonLabels();
      const activeTile = state.projects.find((p) => p.project_dir === state.projectDir);
      if (activeTile) {
        const doneN = [1, 2, 3, 4, 5].filter(
          (i) => msg.stages[String(i)]?.status === "completed"
        ).length;
        if (activeTile.completed_stages !== doneN) {
          activeTile.completed_stages = doneN;
          activeTile.is_running = Boolean(state.runnerRunning);
          renderProjectsGrid();
        }
      }
    }
    if (msg.training_metrics && msg.training_metrics.length) {
      renderLiveConvergence(msg.training_metrics);
    }
  }

  function startHttpLogPolling() {
    if (state.pollTimer) clearInterval(state.pollTimer);
    state.pollTimer = setInterval(async () => {
      if (!state.projectDir) return;
      if (!state.runnerRunning && state.wsConnected) return;
      try {
        const res = await apiJson(
          `/api/pipeline/logs?project_dir=${encodeURIComponent(
            state.projectDir
          )}&since=${state.logSeq}`
        );
        applyLogPayload(res, false);
      } catch {
        /* ignore transient poll error */
      }
    }, 1500);
  }

  function connectLogWebSocket(projectDir) {
    if (state.ws) {
      try {
        state.ws.close();
      } catch {
        /* ignore */
      }
      state.ws = null;
    }
    state.wsConnected = false;
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const wsUrl = `${proto}://${location.host}/ws/logs?project_dir=${encodeURIComponent(projectDir)}`;
    const ws = new WebSocket(wsUrl);
    state.ws = ws;

    ws.onopen = () => {
      state.wsConnected = true;
    };
    ws.onclose = () => {
      state.wsConnected = false;
    };
    ws.onerror = () => {
      state.wsConnected = false;
    };
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        applyLogPayload(msg, msg.type === "init");
      } catch {
        /* ignore */
      }
    };
  }

  function renderLiveConvergence(rows) {
    const box = $("#live-convergence-chart");
    if (!rows || rows.length < 2) {
      box.innerHTML = `<div class="empty-state">No training metrics yet. Run Stage 3 to see live Vina &amp; QED curves.</div>`;
      return;
    }
    const w = 440;
    const h = 230;
    const pad = { l: 44, r: 16, t: 20, b: 30 };
    const xs = rows.map((r, i) => Number(r.step ?? i));
    const topV = rows.map((r) => Number(r.top10_docking ?? r.mean_docking ?? -5));
    const meanV = rows.map((r) => Number(r.mean_docking ?? -5));
    const xMin = Math.min(...xs);
    const xMax = Math.max(...xs) || 1;
    const yAll = topV.concat(meanV).filter((v) => Number.isFinite(v));
    const yMin = Math.min(...yAll) - 0.5;
    const yMax = Math.max(...yAll) + 0.5;
    const sx = (x) => pad.l + ((x - xMin) / Math.max(1e-6, xMax - xMin)) * (w - pad.l - pad.r);
    const sy = (y) => pad.t + ((yMax - y) / Math.max(1e-6, yMax - yMin)) * (h - pad.t - pad.b);

    const pathOf = (arr) =>
      arr
        .map((y, i) => `${i === 0 ? "M" : "L"}${sx(xs[i]).toFixed(1)},${sy(y).toFixed(1)}`)
        .join(" ");

    const last = rows[rows.length - 1];
    const primLbl = engineShortLabel(state.projectData?.config?.docking?.primary_engine || "unidock_vina");
    box.innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="100%">
      <line x1="${pad.l}" y1="${h - pad.b}" x2="${w - pad.r}" y2="${h - pad.b}" stroke="#334155" />
      <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${h - pad.b}" stroke="#334155" />
      <path d="${pathOf(meanV)}" fill="none" stroke="#38bdf8" stroke-width="2" />
      <path d="${pathOf(topV)}" fill="none" stroke="#10b981" stroke-width="2.4" />
      <text x="${pad.l}" y="13" fill="#94a3b8" font-size="10.5">Step ${last.step} · Top-10 ${escHtml(primLbl)}: ${fmtNum(last.top10_docking)} · Mean QED: ${fmtNum(last.mean_qed)}</text>
      <text x="4" y="${pad.t + 8}" fill="#94a3b8" font-size="9.5">${yMax.toFixed(1)}</text>
      <text x="4" y="${h - pad.b}" fill="#94a3b8" font-size="9.5">${yMin.toFixed(1)}</text>
      <text x="${w - 86}" y="${h - 8}" fill="#10b981" font-size="10">■ Top-10</text>
      <text x="${w - 150}" y="${h - 8}" fill="#38bdf8" font-size="10">■ Batch</text>
    </svg>`;
  }

  async function triggerPipelineRun(mode, stage = null, triggerBtn = null, opts = {}) {
    clearPipelineError();
    if (!state.projectDir) {
      showPipelineError("Select or create a project on the Dashboard first.");
      return;
    }
    const sampleOnlyFromCkpt = Boolean(opts.sampleOnlyFromCheckpoint);

    // Pre-run readiness checks so invalid states report clearly immediately
    const pdbId = ($("#s1-pdb_id")?.value || "").trim().toUpperCase();
    if (mode !== "smoke_test" && (!pdbId || pdbId.length !== 4) && (mode === "full" || stage === 1)) {
      switchStageTab(1);
      showPipelineError("Stage 1 requires a valid 4-character PDB ID (e.g., 6G37).");
      return;
    }
    if (
      mode !== "smoke_test" &&
      (mode === "full" || stage === 2) &&
      state.smiStatus &&
      !state.smiStatus.exists
    ) {
      switchStageTab(2);
      showPipelineError(
        `Stage 2 building-block .smi file does not exist: ${state.smiStatus.resolved_path || $("#s2-block_smi_path")?.value}`
      );
      return;
    }

    // Instant visual feedback on click
    const runBtns = [
      $("#btn-run-full"),
      $("#btn-run-resume"),
      $("#btn-run-active-stage"),
      $("#btn-finish-from-ckpt"),
    ];
    runBtns.forEach((b) => {
      if (b) b.disabled = true;
    });
    if (triggerBtn) triggerBtn.textContent = "⏳ Starting...";
    const term = $("#log-terminal");
    if (term) {
      term.textContent = sampleOnlyFromCkpt
        ? "Saving configuration & starting early EMA sampling from Stage 3 checkpoint..."
        : "Saving configuration & starting pipeline...";
    }
    $("#console-status-line").textContent = "Saving config & spawning pipeline subprocess...";
    state.logSeq = 0;

    let cfgPayload = null;
    if (mode !== "smoke_test") {
      try {
        cfgPayload = collectConfigFromForm();
      } catch (err) {
        updateRunButtonLabels();
        runBtns.forEach((b) => {
          if (b) b.disabled = false;
        });
        showPipelineError(`Failed reading form values: ${err.message}`);
        return;
      }
    }

    try {
      const res = await apiJson("/api/pipeline/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          project_dir: state.projectDir,
          mode,
          stage,
          pdb_id: pdbId || null,
          config: cfgPayload,
          sample_only_from_checkpoint: sampleOnlyFromCkpt,
        }),
      });
      setUnsaved(false);
      updateRunnerUi(res);
      if (res.command) {
        appendConsoleLines([`[LAUNCHED] ${res.command}`]);
      }
      connectLogWebSocket(state.projectDir);
      startHttpLogPolling();
      toast(
        sampleOnlyFromCkpt
          ? "Started EMA sampling from Stage 3 checkpoint → Stages 4–5."
          : `Started pipeline (${mode}${stage ? " Stage " + stage : ""}).`,
        "ok"
      );
    } catch (err) {
      state.runnerRunning = false;
      runBtns.forEach((b) => {
        if (b) b.disabled = false;
      });
      if ($("#btn-finish-from-ckpt")) {
        $("#btn-finish-from-ckpt").textContent =
          "⚡ Finish from Checkpoint (Sample → Stage 4–5)";
      }
      updateRunButtonLabels();
      showPipelineError(`Launch failed: ${err.message}`);
    }
  }

  // ------------------------------------------------------------------
  // 3D POSE STUDIO (Refinement #3: Persistent Receptor & Ref, Instant Mode Swap)
  // ------------------------------------------------------------------
  function getModesForEntry(entry, engineId) {
    if (!entry) return [];
    const cid = canonEngineId(engineId);
    if (entry.engine_modes && Array.isArray(entry.engine_modes[cid])) {
      return entry.engine_modes[cid];
    }
    if (cid === "unidock_vinardo") return entry.vinardo_modes || [];
    if (cid === "unidock_vina") return entry.vina_modes || [];
    return [];
  }

  function getScoreForEntry(entry, engineId) {
    if (!entry) return null;
    const cid = canonEngineId(engineId);
    if (entry.engine_scores && entry.engine_scores[cid] != null) {
      return entry.engine_scores[cid];
    }
    if (cid === "unidock_vina") return entry.vina_kcal ?? entry.primary_score ?? null;
    if (cid === "unidock_vinardo") return entry.vinardo_kcal ?? null;
    return entry.primary_score ?? null;
  }

  function renderPoseEngineTabs() {
    const wrap = $("#pose-engine-switch");
    if (!wrap) return;
    const avail = state.catalog?.available_engines;
    const enginesList =
      Array.isArray(avail) && avail.length
        ? avail
        : [
            { engine_id: "unidock_vina", short_label: "Vina" },
            { engine_id: "unidock_vinardo", short_label: "Vinardo" },
          ];
    const validIds = enginesList.map((e) => canonEngineId(e.engine_id));
    if (!validIds.includes(canonEngineId(state.engine))) {
      state.engine = validIds[0] || "unidock_vina";
    }
    const curCid = canonEngineId(state.engine);
    wrap.innerHTML = enginesList
      .map((e) => {
        const cid = canonEngineId(e.engine_id);
        const lbl = e.short_label || engineShortLabel(cid);
        const active = cid === curCid ? "active" : "";
        return `<button class="seg-btn ${active}" data-engine="${escHtml(cid)}">${escHtml(lbl)}</button>`;
      })
      .join("");

    wrap.querySelectorAll(".seg-btn").forEach((b) =>
      b.addEventListener("click", async () => {
        state.engine = canonEngineId(b.dataset.engine);
        state.mode = 1;
        wrap.querySelectorAll(".seg-btn").forEach((x) =>
          x.classList.toggle("active", canonEngineId(x.dataset.engine) === state.engine)
        );
        renderPoseHitList();
        renderModePills();
        if (state.poseViewMode !== "3d") {
          refresh2DInteractionPane();
        }
        await swapActiveHitPose(true);
        await syncOverlayModels();
      })
    );
  }

  async function loadPoseCatalog(projectDir) {
    try {
      const cat = await apiJson(
        `/api/poses/catalog?project_dir=${encodeURIComponent(projectDir)}`
      );
      state.catalog = cat;
      state.engine = canonEngineId(cat.primary_engine || "unidock_vina");
      renderPoseEngineTabs();
      const entries = cat.entries || [];
      $("#nav-pose-count").textContent = String(entries.length);
      renderPoseHitList();
      if (entries.length) {
        const firstHit = entries.find((e) => !e.is_reference) || entries[0];
        state.selectedMolId = firstHit.mol_id;
        state.mode = 1;
        renderPoseHitList();
        renderModePills();
        renderPoseInspector(firstHit);
      }
    } catch {
      state.catalog = null;
      $("#nav-pose-count").textContent = "0";
    }
  }

  function getEntryById(molId) {
    return (state.catalog?.entries || []).find((e) => e.mol_id === molId) || null;
  }

  function getRefEntry() {
    return (state.catalog?.entries || []).find((e) => e.is_reference) || null;
  }

  function parseResidueKey(resKey) {
    const m = /^([A-Z]{2,4})(-?\d+)(?:\.([A-Za-z0-9]))?$/i.exec(String(resKey || "").trim());
    if (!m) return null;
    return { resn: m[1].toUpperCase(), resi: Number(m[2]), chain: m[3] || "A" };
  }

  function renderPoseHitList() {
    const list = $("#pose-hit-list");
    const entries = state.catalog?.entries || [];
    if (!entries.length) {
      list.innerHTML = `<div class="empty-state">No Stage 5 poses available.</div>`;
      return;
    }
    // Pin reference first, then ranked hits
    const sorted = [...entries].sort((a, b) => {
      if (a.is_reference && !b.is_reference) return -1;
      if (!a.is_reference && b.is_reference) return 1;
      return (a.consensus_rank ?? 999) - (b.consensus_rank ?? 999);
    });

    list.innerHTML = sorted
      .map((e) => {
        const sel = e.mol_id === state.selectedMolId ? "selected" : "";
        const refCls = e.is_reference ? "is-ref" : "";
        const checked = state.overlays.has(e.mol_id) ? "checked" : "";
        const pbDot = e.posebusters_pass === true ? "✓" : e.posebusters_pass === false ? "✗" : "";
        const rankTxt = e.is_reference ? "REF" : `#${e.consensus_rank ?? "—"}`;
        const dispScore = getScoreForEntry(e, state.engine);
        return `<div class="hit-item ${sel} ${refCls}" data-mol="${escHtml(e.mol_id)}">
          <input type="checkbox" class="overlay-chk" data-overlay="${escHtml(e.mol_id)}" ${checked} title="Superpose in 3D" />
          <div>
            <div class="hit-title">${escHtml(rankTxt)} ${escHtml(e.mol_id)}</div>
            <div class="hit-sub">QED ${fmtNum(e.qed)} · PB ${pbDot}</div>
          </div>
          <div class="hit-score">${fmtNum(dispScore)}</div>
        </div>`;
      })
      .join("");

    $$(".hit-item").forEach((el) =>
      el.addEventListener("click", (ev) => {
        if (ev.target.classList.contains("overlay-chk")) return;
        selectHit(el.dataset.mol);
      })
    );

    $$(".overlay-chk").forEach((chk) =>
      chk.addEventListener("change", () => {
        const mid = chk.dataset.overlay;
        if (chk.checked) state.overlays.add(mid);
        else state.overlays.delete(mid);
        syncOverlayModels();
      })
    );
  }

  function renderModePills() {
    const entry = getEntryById(state.selectedMolId);
    const pillsWrap = $("#mode-pills");
    if (!entry) {
      pillsWrap.innerHTML = "";
      return;
    }
    const modesArr = getModesForEntry(entry, state.engine);
    const count = Math.max(1, modesArr.length);
    if (state.mode > count) state.mode = 1;
    const unitSfx = engineUnitSuffix(state.engine);
    const engLbl = engineShortLabel(state.engine);

    pillsWrap.innerHTML = Array.from({ length: count }, (_, idx) => {
      const mIdx = idx + 1;
      const meta = modesArr[idx] || {};
      const scVal = meta.score ?? meta.affinity_kcal;
      const aff = scVal != null ? `${fmtNum(scVal)}${unitSfx}` : "";
      const active = mIdx === state.mode ? "active" : "";
      return `<button class="mode-pill ${active}" data-mode="${mIdx}" title="Mode ${mIdx}: ${aff}">M${mIdx}</button>`;
    }).join("");

    const activeMeta = modesArr[state.mode - 1] || {};
    const activeSc = activeMeta.score ?? activeMeta.affinity_kcal;
    const affStr = activeSc != null ? `${fmtNum(activeSc)}${unitSfx}` : "—";
    const rmsdStr =
      activeMeta.rmsd_to_mode1 != null
        ? `RMSD ${fmtNum(activeMeta.rmsd_to_mode1)} Å`
        : activeMeta.rmsd_lb != null
          ? `RMSD ${fmtNum(activeMeta.rmsd_lb)} Å`
          : "";
    $("#active-mode-readout").textContent =
      `${engLbl} M${state.mode}/${count} · ${affStr}${rmsdStr ? " · " + rmsdStr : ""}`;

    $$(".mode-pill").forEach((b) =>
      b.addEventListener("click", () => selectMode(Number(b.dataset.mode)))
    );
  }

  async function ensure3DSceneLoaded() {
    if (!state.projectDir || !state.catalog) return;
    if (typeof window.$3Dmol === "undefined") {
      toast("3Dmol.js library not loaded.", "err");
      return;
    }
    const container = $("#mol3d-viewer");
    const sc = state.scene;

    if (!sc.viewer) {
      sc.viewer = window.$3Dmol.createViewer(container, {
        backgroundColor: sc.whiteBg ? "#ffffff" : "#070d19",
      });
    }

    // Load receptor & crystal reference ONCE per project (Refinement #3)
    if (sc.loadedProjectDir !== state.projectDir) {
      sc.viewer.removeAllModels();
      sc.viewer.removeAllSurfaces();
      sc.viewer.removeAllShapes();
      sc.viewer.removeAllLabels();
      sc.receptorModel = null;
      sc.refModel = null;
      sc.receptorSurface = null;
      sc.boxShapes = [];
      sc.pocketLabels = [];
      sc.interactionShapes = [];
      sc.interactionLabels = [];
      sc.activeHitModel = null;
      sc.overlayModels.clear();
      sc.poseCache.clear();
      sc.contactsCache.clear();

      try {
        const recPdb = await apiText(
          `/api/poses/receptor?project_dir=${encodeURIComponent(state.projectDir)}`
        );
        sc.receptorModel = sc.viewer.addModel(recPdb, "pdb");

        try {
          const refSdf = await apiText(
            `/api/poses/reference?project_dir=${encodeURIComponent(state.projectDir)}`
          );
          sc.refModel = sc.viewer.addModel(refSdf, "sdf");
        } catch {
          sc.refModel = null;
        }

        sc.loadedProjectDir = state.projectDir;
        applyReceptorAndRefStyles(true);
        syncDockingBoxShape();
      } catch (err) {
        toast(`Failed loading 3D receptor: ${err.message}`, "err");
        return;
      }
    }

    await swapActiveHitPose(true);
    await syncOverlayModels();
  }

  function applyReceptorAndRefStyles(zoomAfter = false) {
    const sc = state.scene;
    if (!sc.viewer || !sc.receptorModel) return;

    const styleMode = $("#sel-rec-style").value;
    const showPocket = $("#chk-pocket-sticks").checked;
    const showLabels = $("#chk-pocket-labels").checked;
    const showRef = $("#chk-show-ref").checked;

    // Clear receptor styles & pocket labels cleanly without reloading model
    sc.receptorModel.setStyle({}, {});
    sc.pocketLabels.forEach((lbl) => sc.viewer.removeLabel(lbl));
    sc.pocketLabels = [];

    if (styleMode === "cartoon" || styleMode === "cartoon_surface") {
      sc.receptorModel.setStyle(
        {},
        { cartoon: { color: "#64748b", opacity: 0.84, thickness: 0.35 } }
      );
    }

    // Surface management (created lazily once, toggled cleanly)
    const wantSurface = styleMode === "surface" || styleMode === "cartoon_surface";
    if (wantSurface && !sc.receptorSurface) {
      sc.receptorSurface = sc.viewer.addSurface(
        window.$3Dmol.SurfaceType.VDW,
        { opacity: 0.24, color: "#cbd5e1" },
        { model: sc.receptorModel }
      );
    } else if (!wantSurface && sc.receptorSurface) {
      sc.viewer.removeSurface(sc.receptorSurface);
      sc.receptorSurface = null;
    }

    // Crystal reference ligand style (vibrant emerald carbons)
    if (sc.refModel) {
      if (showRef) {
        sc.refModel.setStyle(
          {},
          { stick: { colorscheme: "greenCarbon", radius: 0.17, opacity: 0.92 } }
        );
      } else {
        sc.refModel.setStyle({}, {});
      }
    }

    // Highlight 5 Å pocket sticks & active hit contacts (amber = shared, sky = hit-only)
    const entry = getEntryById(state.selectedMolId);
    const refEntry = getRefEntry();
    const refResSet = new Set(Object.keys(refEntry?.interactions || {}));
    const activeInterMap = state.activeContacts?.interactions || entry?.interactions || {};
    const hitContacts = Object.keys(activeInterMap);

    if (showPocket) {
      // Base 5 Å pocket residues muted grey (keeps N/O/S CPK)
      if (sc.refModel) {
        sc.receptorModel.setStyle(
          { within: { distance: 5.0, sel: { model: sc.refModel } }, byres: true },
          {
            cartoon:
              styleMode === "cartoon" || styleMode === "cartoon_surface"
                ? { color: "#64748b", opacity: 0.84, thickness: 0.35 }
                : undefined,
            stick: { colorscheme: "default", radius: 0.1 },
          }
        );
        sc.receptorModel.setStyle(
          {
            within: { distance: 5.0, sel: { model: sc.refModel } },
            byres: true,
            elem: "C",
          },
          {
            cartoon:
              styleMode === "cartoon" || styleMode === "cartoon_surface"
                ? { color: "#64748b", opacity: 0.84, thickness: 0.35 }
                : undefined,
            stick: { color: "#94a3b8", radius: 0.1 },
          }
        );
      }
      // Color contacting sidechain carbons distinctly: amber/gold (shared) vs sky (hit-only)
      const labelBg = sc.whiteBg ? "rgba(15,23,42,0.8)" : "rgba(15,23,42,0.88)";
      hitContacts.forEach((resKey) => {
        const parsed = parseResidueKey(resKey);
        if (!parsed) return;
        const isShared = refResSet.has(resKey);
        const col = isShared ? "#f59e0b" : "#38bdf8";
        sc.receptorModel.setStyle(
          { chain: parsed.chain, resi: parsed.resi },
          {
            cartoon:
              styleMode === "cartoon" || styleMode === "cartoon_surface"
                ? { color: "#64748b", opacity: 0.84, thickness: 0.35 }
                : undefined,
            stick: { colorscheme: "default", radius: 0.16 },
          }
        );
        sc.receptorModel.setStyle(
          { chain: parsed.chain, resi: parsed.resi, elem: "C" },
          {
            cartoon:
              styleMode === "cartoon" || styleMode === "cartoon_surface"
                ? { color: "#64748b", opacity: 0.84, thickness: 0.35 }
                : undefined,
            stick: { color: col, radius: 0.16 },
          }
        );
        if (showLabels) {
          const lbl = sc.viewer.addLabel(
            `${parsed.resn}${parsed.resi}`,
            {
              fontSize: 10.5,
              fontColor: col,
              backgroundColor: labelBg,
              backgroundOpacity: 0.78,
              borderRadius: 4,
              padding: 2,
            },
            { model: sc.receptorModel, chain: parsed.chain, resi: parsed.resi, atom: "CA" }
          );
          sc.pocketLabels.push(lbl);
        }
      });
    }

    if (zoomAfter) {
      zoomToPocket();
    } else {
      sc.viewer.render();
    }
  }

  // Safeguard #2: Clear ONLY interaction cylinders & distance labels (preserve Grid Box & pocket labels)
  function clearInteractionGraphics() {
    const sc = state.scene;
    if (!sc.viewer) return;
    sc.interactionShapes.forEach((s) => sc.viewer.removeShape(s));
    sc.interactionShapes = [];
    sc.interactionLabels.forEach((l) => sc.viewer.removeLabel(l));
    sc.interactionLabels = [];
  }

  function drawInteractionGraphics(contacts3d) {
    const sc = state.scene;
    if (!sc.viewer) return;
    clearInteractionGraphics();

    const showPolar = $("#chk-polar-lines")?.checked ?? true;
    const showHydro = $("#chk-hydro-lines")?.checked ?? false;
    const labelBg = sc.whiteBg ? "rgba(15,23,42,0.82)" : "rgba(2,6,23,0.82)";

    (contacts3d || []).forEach((c) => {
      if (!c.ligand_xyz || !c.protein_xyz) return;
      const isHydro = c.type === "Hydrophobic";
      if (isHydro && !showHydro) return;
      if (!isHydro && !showPolar) return;

      const color = INTERACTION_COLORS[c.type] || "#facc15";
      const start = { x: c.ligand_xyz[0], y: c.ligand_xyz[1], z: c.ligand_xyz[2] };
      const end = { x: c.protein_xyz[0], y: c.protein_xyz[1], z: c.protein_xyz[2] };

      const cyl = sc.viewer.addCylinder({
        start,
        end,
        radius: isHydro ? 0.035 : 0.055,
        dashed: true,
        dashLength: 0.22,
        gapLength: 0.16,
        color,
        opacity: isHydro ? 0.55 : 0.95,
      });
      sc.interactionShapes.push(cyl);

      if (!isHydro && c.distance_angstrom != null) {
        const mid = {
          x: (start.x + end.x) / 2,
          y: (start.y + end.y) / 2,
          z: (start.z + end.z) / 2,
        };
        const lbl = sc.viewer.addLabel(`${Number(c.distance_angstrom).toFixed(1)} Å`, {
          position: mid,
          fontSize: 9.5,
          fontColor: color,
          backgroundColor: labelBg,
          backgroundOpacity: 0.8,
          borderRadius: 3,
          padding: 2,
        });
        sc.interactionLabels.push(lbl);
      }
    });
    sc.viewer.render();
  }

  async function fetchContactsForActivePose() {
    if (!state.projectDir || !state.selectedMolId) return null;
    const key = `${state.selectedMolId}:${state.engine}:${state.mode}`;
    if (state.scene.contactsCache.has(key)) {
      return state.scene.contactsCache.get(key);
    }
    const entry = getEntryById(state.selectedMolId);
    const primaryCid = canonEngineId(state.catalog?.primary_engine || "unidock_vina");
    if (
      canonEngineId(state.engine) === primaryCid &&
      state.mode === 1 &&
      entry &&
      entry.interactions_3d
    ) {
      const payload = {
        interactions: entry.interactions || {},
        interactions_3d: entry.interactions_3d || [],
        ref_interaction_recovery_pct: entry.ref_interaction_recovery_pct,
        source: state.catalog?.interaction_backend || "plip",
      };
      state.scene.contactsCache.set(key, payload);
      return payload;
    }
    try {
      const url = `/api/poses/contacts?project_dir=${encodeURIComponent(
        state.projectDir
      )}&mol_id=${encodeURIComponent(state.selectedMolId)}&engine=${encodeURIComponent(
        state.engine
      )}&mode=${state.mode}`;
      const data = await apiJson(url);
      state.scene.contactsCache.set(key, data);
      return data;
    } catch {
      return {
        interactions: entry?.interactions || {},
        interactions_3d: [],
        ref_interaction_recovery_pct: entry?.ref_interaction_recovery_pct,
        source: "fallback",
      };
    }
  }

  function syncDockingBoxShape() {
    const sc = state.scene;
    if (!sc.viewer) return;
    sc.boxShapes.forEach((s) => sc.viewer.removeShape(s));
    sc.boxShapes = [];
    if (!$("#chk-show-box").checked || !state.catalog) {
      sc.viewer.render();
      return;
    }
    const c = state.catalog.box_center || [0, 0, 0];
    const sz = state.catalog.box_size || [20, 20, 20];
    const shape = sc.viewer.addBox({
      center: { x: c[0], y: c[1], z: c[2] },
      dimensions: { w: sz[0], h: sz[1], d: sz[2] },
      color: "#38bdf8",
      wireframe: true,
      opacity: 0.75,
    });
    sc.boxShapes.push(shape);
    sc.viewer.render();
  }

  async function fetchPoseSdfCached(molId, engine, mode) {
    const key = `${molId}:${engine}:${mode}`;
    if (state.scene.poseCache.has(key)) return state.scene.poseCache.get(key);
    const url = `/api/poses/${encodeURIComponent(molId)}?project_dir=${encodeURIComponent(
      state.projectDir
    )}&engine=${encodeURIComponent(engine)}&mode=${mode}`;
    const sdf = await apiText(url);
    state.scene.poseCache.set(key, sdf);
    return sdf;
  }

  async function swapActiveHitPose(updatePocketHighlights = true) {
    const sc = state.scene;
    if (!sc.viewer || !state.selectedMolId) return;
    try {
      const [sdf, contactData] = await Promise.all([
        fetchPoseSdfCached(state.selectedMolId, state.engine, state.mode),
        fetchContactsForActivePose(),
      ]);
      state.activeContacts = contactData;
      if (sc.activeHitModel) {
        sc.viewer.removeModel(sc.activeHitModel);
        sc.activeHitModel = null;
      }
      sc.activeHitModel = sc.viewer.addModel(sdf, "sdf");
      sc.activeHitModel.setStyle(
        {},
        { stick: { colorscheme: "cyanCarbon", radius: 0.21 } }
      );
      if (updatePocketHighlights) {
        applyReceptorAndRefStyles(false);
      }
      drawInteractionGraphics(contactData?.interactions_3d || []);
      renderPoseInspector(getEntryById(state.selectedMolId));
      sc.viewer.render();
    } catch (err) {
      toast(`Pose load error: ${err.message}`, "err");
    }
  }

  async function syncOverlayModels() {
    const sc = state.scene;
    if (!sc.viewer) return;
    // Remove unchecked overlays
    for (const [mid, model] of sc.overlayModels.entries()) {
      if (!state.overlays.has(mid)) {
        sc.viewer.removeModel(model);
        sc.overlayModels.delete(mid);
      }
    }
    // Add newly checked overlays
    let idx = 0;
    for (const mid of state.overlays) {
      if (sc.overlayModels.has(mid)) {
        idx++;
        continue;
      }
      try {
        const sdf = await fetchPoseSdfCached(mid, state.engine, 1);
        const col = OVERLAY_COLORS[idx % OVERLAY_COLORS.length];
        const m = sc.viewer.addModel(sdf, "sdf");
        m.setStyle(
          {},
          { stick: { colorscheme: "default", color: col, radius: 0.16, opacity: 0.85 } }
        );
        sc.overlayModels.set(mid, m);
      } catch {
        /* ignore missing */
      }
      idx++;
    }
    sc.viewer.render();
  }

  function zoomToPocket() {
    const sc = state.scene;
    if (!sc.viewer) return;
    if (sc.refModel) sc.viewer.zoomTo({ model: sc.refModel }, 350);
    else if (sc.activeHitModel) sc.viewer.zoomTo({ model: sc.activeHitModel }, 350);
    else sc.viewer.zoomTo({}, 350);
  }

  function setPoseViewMode(mode) {
    state.poseViewMode = mode;
    $$(".view-mode-btn").forEach((b) =>
      b.classList.toggle("active", b.dataset.poseView === mode)
    );
    const stage = $("#pose-stage-container");
    const p3 = $("#pose-pane-3d");
    const p2 = $("#pose-pane-2d");
    if (!stage || !p3 || !p2) return;
    stage.classList.remove("mode-3d", "mode-2d", "mode-split");
    stage.classList.add(`mode-${mode}`);
    p3.classList.toggle("hidden", mode === "2d");
    p2.classList.toggle("hidden", mode === "3d");
    if (mode !== "3d") {
      refresh2DInteractionPane();
    }
    if (mode !== "2d" && state.scene.viewer) {
      setTimeout(() => state.scene.viewer.resize(), 40);
    }
  }

  function build2DInteractionUrl(molId, fmt = "svg", bustCache = false) {
    const base = `/api/poses/interaction-2d/${encodeURIComponent(
      molId
    )}?project_dir=${encodeURIComponent(state.projectDir)}&engine=${encodeURIComponent(
      state.engine
    )}&mode=${state.mode}&fmt=${encodeURIComponent(fmt)}`;
    return bustCache ? `${base}&t=${Date.now()}` : base;
  }

  function refresh2DInteractionPane(bustCache = false) {
    const canvas = $("#pane-2d-canvas");
    const titleEl = $("#pane-2d-title");
    const spinner = $("#pane-2d-spinner");
    const spinnerText = $("#pane-2d-spinner-text");
    if (!canvas || !state.projectDir || !state.selectedMolId) return;
    const mid = state.selectedMolId;
    const engLbl = engineShortLabel(state.engine);
    const modeNum = state.mode;
    if (titleEl) {
      titleEl.textContent = `2D Protein–Ligand Interactions — ${mid} (${engLbl} · Mode ${modeNum})`;
    }
    const reqId = ++state.i2dReqSeq;
    const svgUrl = build2DInteractionUrl(mid, "svg", bustCache);
    if (spinner) {
      if (spinnerText) {
        spinnerText.textContent = `Rendering ${mid} (${engLbl} Mode ${modeNum})…`;
      }
      spinner.classList.remove("hidden");
    }
    const loader = new Image();
    loader.onload = () => {
      if (reqId !== state.i2dReqSeq) return;
      canvas.innerHTML = "";
      loader.alt = `2D interactions for ${mid} (${engLbl} Mode ${modeNum})`;
      canvas.appendChild(loader);
      if (spinner) spinner.classList.add("hidden");
    };
    loader.onerror = () => {
      if (reqId !== state.i2dReqSeq) return;
      if (spinner) spinner.classList.add("hidden");
      canvas.innerHTML = `<div class="empty-state">Could not render 2D interactions for ${escHtml(
        mid
      )} (${escHtml(engLbl)} Mode ${modeNum}).</div>`;
    };
    loader.src = svgUrl;
  }

  async function selectHit(molId) {
    state.selectedMolId = molId;
    state.mode = 1;
    renderPoseHitList();
    renderModePills();
    renderPoseInspector(getEntryById(molId));
    if (state.poseViewMode !== "3d") {
      refresh2DInteractionPane();
    }
    if (state.scene.viewer) {
      await swapActiveHitPose(true);
    }
  }

  async function selectMode(modeNum) {
    const entry = getEntryById(state.selectedMolId);
    if (!entry) return;
    const modesArr = getModesForEntry(entry, state.engine);
    const maxM = Math.max(1, modesArr.length);
    const clamped = ((modeNum - 1 + maxM) % maxM) + 1;
    state.mode = clamped;
    renderModePills();
    if (state.poseViewMode !== "3d") {
      refresh2DInteractionPane();
    }
    await swapActiveHitPose(true);
  }

  function renderPoseInspector(entry) {
    const box = $("#pose-inspector-content");
    if (!entry) {
      box.innerHTML = `<div class="empty-state">Select a molecule to inspect metrics and contacts.</div>`;
      return;
    }
    const refEntry = getRefEntry();
    const refKeys = new Set(Object.keys(refEntry?.interactions || {}));
    const liveInterMap = state.activeContacts?.interactions || entry.interactions || {};
    const liveRecPct =
      state.activeContacts?.ref_interaction_recovery_pct ??
      entry.ref_interaction_recovery_pct;
    const contacts = Object.entries(liveInterMap);
    const pbBadge =
      entry.posebusters_pass === true
        ? `<span class="status-pill pill-ok">PB PASS (${entry.pb_checks_passed}/${entry.pb_checks_total})</span>`
        : entry.posebusters_pass === false
          ? `<span class="status-pill pill-fail">PB FAIL</span>`
          : `<span class="status-pill pill-muted">PB N/A</span>`;

    const aizStr =
      entry.aizynth_solved === true
        ? `Solved (${entry.aizynth_steps ?? "?"} steps)`
        : entry.aizynth_solved === false
          ? "Unsolved"
          : "—";

    const contactHtml = contacts.length
      ? contacts
          .map(([res, types]) => {
            const shared = refKeys.has(res);
            return `<div class="contact-row ${shared ? "shared" : ""}" data-focus-res="${escHtml(res)}" title="Click to focus residue in 3D">
              <span class="contact-res">${shared ? "★ " : ""}${escHtml(res)}</span>
              <span class="contact-types">${escHtml((types || []).join(", "))}</span>
            </div>`;
          })
          .join("")
      : `<div class="muted small">No pocket contacts recorded.</div>`;

    const routeUrl = `/api/files/route/${encodeURIComponent(entry.mol_id)}?project_dir=${encodeURIComponent(
      state.projectDir
    )}&fmt=svg`;
    const engLbl = engineShortLabel(state.engine);
    const i2dUrl = build2DInteractionUrl(entry.mol_id, "svg", false);

    // Build dynamic score cells for all executed docking engines
    const scoreCells = [];
    const engScores = entry.engine_scores || {};
    const engKeys = Object.keys(engScores).filter((k) => engScores[k] != null);
    if (engKeys.length) {
      engKeys.forEach((eid) => {
        const m = getEngineMeta(eid);
        const unit = m.score_unit === "kcal/mol" ? " (kcal/mol)" : "";
        scoreCells.push(
          `<div class="metric-cell"><div class="mk">${escHtml(m.short_label)}${unit}</div><div class="mv">${fmtNum(engScores[eid])}</div></div>`
        );
      });
    } else {
      scoreCells.push(
        `<div class="metric-cell"><div class="mk">Vina (kcal/mol)</div><div class="mv">${fmtNum(entry.vina_kcal)}</div></div>`,
        `<div class="metric-cell"><div class="mk">Vinardo</div><div class="mv">${fmtNum(entry.vinardo_kcal)}</div></div>`
      );
    }
    const deltaRef = entry.delta_primary_vs_ref ?? entry.delta_vina_vs_ref;
    scoreCells.push(
      `<div class="metric-cell"><div class="mk">ΔRef / LE</div><div class="mv">${fmtNum(deltaRef)} / ${fmtNum(entry.vina_le)}</div></div>`,
      `<div class="metric-cell"><div class="mk">Pose Consensus RMSD</div><div class="mv">${fmtNum(entry.vina_vinardo_rmsd_A)} Å</div></div>`,
      `<div class="metric-cell"><div class="mk">GNINA CNNscore</div><div class="mv">${fmtNum(entry.gnina_cnn_score, 3)}</div></div>`,
      `<div class="metric-cell"><div class="mk">GNINA CNNaffinity</div><div class="mv">${fmtNum(entry.gnina_cnn_affinity)}</div></div>`,
      `<div class="metric-cell"><div class="mk">QED / SA</div><div class="mv">${fmtNum(entry.qed)} / ${fmtNum(entry.sa_score)}</div></div>`,
      `<div class="metric-cell"><div class="mk">MaxSim / ESOL</div><div class="mv">${fmtNum(entry.max_tanimoto_known)} / ${fmtNum(entry.esol_logs)}</div></div>`
    );

    box.innerHTML = `
      <div class="insp-header">
        <div>
          <div class="insp-title">${escHtml(entry.mol_id)}</div>
          <div class="muted small">${entry.is_reference ? "Co-crystallized Reference" : `Consensus Rank #${entry.consensus_rank ?? "—"}`}</div>
        </div>
        ${pbBadge}
      </div>

      <div class="metric-grid-2">
        ${scoreCells.join("")}
      </div>

      ${entry.pb_failed_checks ? `<div class="subcard"><h4>PoseBusters Failed Checks</h4><div class="small muted">${escHtml(entry.pb_failed_checks)}</div></div>` : ""}

      <div class="subcard">
        <h4>Pocket Contacts — ${engLbl} M${state.mode} (${contacts.length}${liveRecPct != null ? ` · ${liveRecPct}% ref recovery` : ""})</h4>
        <div class="contact-list">${contactHtml}</div>
      </div>

      <div class="subcard">
        <h4>2D Interaction Diagram — ${engLbl} M${state.mode} (Click to Split View)</h4>
        <div class="preview-2d-box" id="inspector-2d-preview" title="Open side-by-side 3D + 2D interaction view">
          <img src="${i2dUrl}" alt="2D interaction map for ${escHtml(entry.mol_id)} (${engLbl} M${state.mode})" loading="lazy" />
        </div>
      </div>

      ${
        !entry.is_reference
          ? `<div class="subcard">
              <h4>Synthesis Route (${entry.route_steps ?? "—"} steps · AiZynth: ${escHtml(aizStr)})</h4>
              <div class="muted small">${escHtml(entry.reactions || "—")}</div>
              <div class="muted small">Blocks: ${escHtml(entry.building_block_ids || "—")}</div>
              ${entry.route_diagram_svg ? `<div class="route-svg-box mt-8"><img src="${routeUrl}" alt="Synthesis route for ${escHtml(entry.mol_id)}" /></div>` : ""}
            </div>`
          : ""
      }
    `;

    $$(".contact-row").forEach((el) =>
      el.addEventListener("click", () => {
        const parsed = parseResidueKey(el.dataset.focusRes);
        if (parsed && state.scene.viewer && state.scene.receptorModel) {
          state.scene.viewer.zoomTo(
            { model: state.scene.receptorModel, chain: parsed.chain, resi: parsed.resi },
            350
          );
        }
      })
    );
    $("#inspector-2d-preview")?.addEventListener("click", () => setPoseViewMode("split"));
  }

  // ------------------------------------------------------------------
  // Publication Figure Gallery & Lightbox Modal
  // ------------------------------------------------------------------
  async function loadFiguresManifest(projectDir) {
    if (!projectDir) return;
    try {
      const m = await apiJson(
        `/api/figures/manifest?project_dir=${encodeURIComponent(projectDir)}`
      );
      state.figuresManifest = m;
      renderFigureGallery(m);
    } catch {
      state.figuresManifest = null;
      renderFigureGallery(null);
    }
  }

  function figFileUrl(relPath, download = false) {
    return `/api/figures/file/${encodeURIComponent(relPath).replace(/%2F/g, "/")}?project_dir=${encodeURIComponent(
      state.projectDir
    )}${download ? "&download=true" : ""}`;
  }

  function openLightbox(fig) {
    const lb = $("#figure-lightbox");
    if (!lb || !fig) return;
    const files = fig.files || {};
    $("#lightbox-title").textContent = `Figure ${fig.number}: ${fig.title}`;
    $("#lightbox-caption").textContent = fig.caption || "";
    $("#lightbox-img").src = `${figFileUrl(files.png || files.svg)}&t=${Date.now()}`;
    $("#lightbox-dl-png").href = files.png ? figFileUrl(files.png, true) : "#";
    $("#lightbox-dl-svg").href = files.svg ? figFileUrl(files.svg, true) : "#";
    $("#lightbox-dl-pdf").href = files.pdf ? figFileUrl(files.pdf, true) : "#";
    lb.classList.remove("hidden");
  }

  function closeLightbox() {
    $("#figure-lightbox")?.classList.add("hidden");
  }

  function renderFigureGallery(manifest) {
    const gal = $("#figure-gallery");
    if (!gal) return;
    const figs = manifest?.figures || [];
    if (!figs.length) {
      gal.innerHTML = `<div class="empty-state">No publication figures generated yet. Click "Generate / Refresh Figures" above.</div>`;
      return;
    }
    const ts = Date.now();
    gal.innerHTML = figs
      .map((f, idx) => {
        const files = f.files || {};
        const thumbUrl = `${figFileUrl(files.png || files.svg)}&t=${ts}`;
        return `<div class="fig-card">
          <div class="fig-card-head">
            <strong>Fig ${f.number} · ${escHtml(f.title)}</strong>
          </div>
          <div class="fig-thumb" data-fig-idx="${idx}" title="Click to zoom">
            <img src="${thumbUrl}" alt="${escHtml(f.title)}" loading="lazy" />
          </div>
          <div class="fig-caption">${escHtml(f.caption || "")}</div>
          <div class="fig-actions">
            ${files.png ? `<a class="btn btn-ghost btn-xs" href="${figFileUrl(files.png, true)}" download>⬇ PNG</a>` : ""}
            ${files.svg ? `<a class="btn btn-ghost btn-xs" href="${figFileUrl(files.svg, true)}" download>⬇ SVG</a>` : ""}
            ${files.pdf ? `<a class="btn btn-ghost btn-xs" href="${figFileUrl(files.pdf, true)}" download>⬇ PDF</a>` : ""}
          </div>
        </div>`;
      })
      .join("");

    $$(".fig-thumb").forEach((el) =>
      el.addEventListener("click", () => {
        const f = figs[Number(el.dataset.figIdx)];
        if (f) openLightbox(f);
      })
    );
  }

  async function regenerateAllFigures(triggerBtn = null) {
    if (!state.projectDir) {
      toast("Open a project first.", "err");
      return;
    }
    const origTxt = triggerBtn?.textContent;
    if (triggerBtn) {
      triggerBtn.disabled = true;
      triggerBtn.textContent = "⏳ Generating Fig 1–8...";
    }
    $("#docx-status-box").textContent = "Generating publication figure suite (Fig 1–Fig 8 + 2D interaction maps + ZIP)...";
    try {
      const m = await apiJson("/api/figures/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ project_dir: state.projectDir, render_pymol: false }),
      });
      state.figuresManifest = m;
      renderFigureGallery(m);
      if (state.poseViewMode !== "3d") refresh2DInteractionPane(true);
      const nFig = (m.figures || []).length;
      const n2d = Object.keys(m.interactions_2d || {}).length;
      $("#docx-status-box").innerHTML = `<strong>Generated ${nFig} publication figures</strong> (PNG + SVG + PDF), ${n2d} 2D interaction maps, and <code>figures_bundle.zip</code>.`;
      toast(`Generated ${nFig} publication figures + ZIP bundle!`, "ok");
    } catch (err) {
      $("#docx-status-box").textContent = `Figure generation error: ${err.message}`;
      toast(`Figure generation failed: ${err.message}`, "err");
    } finally {
      if (triggerBtn) {
        triggerBtn.disabled = false;
        triggerBtn.textContent = origTxt;
      }
    }
  }

  // ------------------------------------------------------------------
  // Results & Analytics View
  // ------------------------------------------------------------------
  function renderResultsView(data) {
    renderLeaderboard(data.consensus_docking || []);
    renderFunnel(data.funnel_attrition || []);

    const convBox = $("#convergence-img-box");
    if (data.artifacts?.has_convergence) {
      const url = `/api/files/convergence?project_dir=${encodeURIComponent(state.projectDir)}&t=${Date.now()}`;
      convBox.innerHTML = `<img src="${url}" alt="Stage 3 convergence curves" />`;
    } else {
      convBox.innerHTML = `<div class="empty-state">No convergence_curves.png found.</div>`;
    }

    const gal = $("#route-gallery");
    const hits = (data.consensus_docking || []).filter((r) => !r.is_reference).slice(0, 9);
    if (!hits.length) {
      gal.innerHTML = `<div class="empty-state">Complete Stage 4 &amp; Stage 5 to browse 2D synthesis routes.</div>`;
    } else {
      gal.innerHTML = hits
        .map((h) => {
          const url = `/api/files/route/${encodeURIComponent(h.mol_id)}?project_dir=${encodeURIComponent(state.projectDir)}&fmt=svg`;
          const primLbl = engineShortLabel(h.primary_engine || state.projectData?.config?.docking?.primary_engine || "unidock_vina");
          const pillSc = h.primary_score ?? h.vina_kcal;
          return `<div class="route-card">
            <div class="route-card-head">
              <strong>#${h.consensus_rank ?? "—"} ${escHtml(h.mol_id)}</strong>
              <span class="status-pill pill-ok">${escHtml(primLbl)} ${fmtNum(pillSc)}</span>
            </div>
            <div class="route-svg-box"><img src="${url}" alt="Route ${escHtml(h.mol_id)}" onerror="this.parentElement.innerHTML='<span class=muted>No diagram</span>'"/></div>
            <div class="muted small mt-8">${escHtml(h.reactions || "")}</div>
          </div>`;
        })
        .join("");
    }
  }

  function renderLeaderboard(rows) {
    const q = ($("#leaderboard-search")?.value || "").trim().toLowerCase();
    const filtered = rows.filter(
      (r) =>
        !q ||
        String(r.mol_id || "").toLowerCase().includes(q) ||
        String(r.canon_smiles || "").toLowerCase().includes(q)
    );
    const col = state.sortCol;
    const asc = state.sortAsc ? 1 : -1;
    filtered.sort((a, b) => {
      const va = a[col];
      const vb = b[col];
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      if (typeof va === "number" && typeof vb === "number") return (va - vb) * asc;
      return String(va).localeCompare(String(vb)) * asc;
    });

    const tbody = $("#leaderboard-tbody");
    if (!filtered.length) {
      tbody.innerHTML = `<tr><td colspan="14" class="empty-state">No Stage 5 leaderboard entries.</td></tr>`;
      return;
    }
    tbody.innerHTML = filtered
      .map((r) => {
        const refCls = r.is_reference ? "ref-row" : "";
        const pb =
          r.posebusters_pass === true
            ? `<span class="status-pill pill-ok">PASS</span>`
            : r.posebusters_pass === false
              ? `<span class="status-pill pill-fail">FAIL</span>`
              : "—";
        const az =
          r.aizynth_solved === true
            ? `<span class="status-pill pill-ok">Yes</span>`
            : r.aizynth_solved === false
              ? `<span class="status-pill pill-warn">No</span>`
              : "—";
        return `<tr class="clickable-row ${refCls}" data-jump-mol="${escHtml(r.mol_id)}">
          <td>${r.is_reference ? "REF" : escHtml(r.consensus_rank ?? "—")}</td>
          <td><strong>${escHtml(r.mol_id)}</strong></td>
          <td>${fmtNum(r.vina_kcal)}</td>
          <td>${fmtNum(r.delta_vina_vs_ref)}</td>
          <td>${fmtNum(r.vina_le)}</td>
          <td>${fmtNum(r.vinardo_kcal)}</td>
          <td>${fmtNum(r.vina_vinardo_rmsd_A)}</td>
          <td>${fmtNum(r.gnina_cnn_score, 3)}</td>
          <td>${fmtNum(r.gnina_cnn_affinity)}</td>
          <td>${pb}</td>
          <td>${fmtNum(r.qed)}</td>
          <td>${fmtNum(r.max_tanimoto_known)}</td>
          <td>${az}</td>
          <td>${escHtml(r.route_steps ?? "—")}</td>
        </tr>`;
      })
      .join("");

    $$("#leaderboard-tbody tr.clickable-row").forEach((tr) =>
      tr.addEventListener("click", async () => {
        const mid = tr.dataset.jumpMol;
        switchView("pose3d");
        await ensure3DSceneLoaded();
        await selectHit(mid);
      })
    );
  }

  function renderFunnel(rows) {
    const box = $("#funnel-chart");
    if (!rows.length) {
      box.innerHTML = `<div class="empty-state">No Stage 4 funnel data available.</div>`;
      return;
    }
    const maxC = Math.max(
      1,
      ...rows.map((r) => Number(r.surviving ?? r.count ?? r.remaining ?? 0))
    );
    box.innerHTML = rows
      .map((r) => {
        const cnt = Number(r.surviving ?? r.count ?? r.remaining ?? 0);
        const pct = Math.max(2, Math.round((cnt / maxC) * 100));
        const lbl = r.stage_label || r.step || r.filter_step || "Step";
        return `<div class="funnel-row">
          <div class="funnel-label">${escHtml(lbl)}</div>
          <div class="funnel-track"><div class="funnel-bar" style="width:${pct}%"></div></div>
          <div class="funnel-count">${cnt.toLocaleString()}</div>
        </div>`;
      })
      .join("");
  }

  // ------------------------------------------------------------------
  // Reports & Export
  // ------------------------------------------------------------------
  function updateDownloadButtons(art) {
    const map = {
      docx: art.has_docx,
      bib: art.has_bib,
      md: art.has_md,
      tex: art.has_tex,
      consensus_csv: art.has_pose_catalog,
      csv: art.has_top_csv,
      config: Boolean(state.projectDir),
    };
    $$(".dl-card").forEach((btn) => {
      btn.disabled = !map[btn.dataset.dl];
    });
    $("#btn-open-pymol").disabled = !art.has_pymol_pml;
    $("#btn-dl-admet-smi").disabled = !art.has_admet_smi;
    $("#btn-dl-swiss-smi").disabled = !art.has_swiss_smi;
  }

  function triggerDownload(kind) {
    if (!state.projectDir) return;
    window.location.href = `/api/report/download/${encodeURIComponent(kind)}?project_dir=${encodeURIComponent(
      state.projectDir
    )}`;
  }

  // ------------------------------------------------------------------
  // Event Wiring & Startup
  // ------------------------------------------------------------------
  function wireEvents() {
    $$(".nav-item").forEach((b) =>
      b.addEventListener("click", () => switchView(b.dataset.view))
    );
    $$(".tab-btn").forEach((b) =>
      b.addEventListener("click", () => switchStageTab(b.dataset.stageTab))
    );
    $("#btn-theme-toggle").addEventListener("click", toggleTheme);

    $("#btn-shutdown").addEventListener("click", async () => {
      try {
        await apiJson("/api/shutdown", { method: "POST" });
        toast("Server shutting down...", "info");
        setTimeout(() => window.close(), 400);
      } catch {
        window.close();
      }
    });

    $("#btn-create-project").addEventListener("click", async () => {
      try {
        const res = await apiJson("/api/projects/create", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            project_dir: $("#new-proj-dir").value.trim(),
            pdb_id: $("#new-proj-pdb").value.trim().toUpperCase(),
            preset: $("#new-proj-preset").value,
          }),
        });
        toast(`Created project ${res.project_dir}`, "ok");
        await refreshProjects(false);
        await loadProject(res.project_dir);
      } catch (err) {
        toast(`Create failed: ${err.message}`, "err");
      }
    });

    $("#btn-open-project-path").addEventListener("click", () => {
      const p = $("#new-proj-dir").value.trim();
      if (p) loadProject(p);
    });

    $("#btn-quick-smoke").addEventListener("click", async () => {
      try {
        const res = await apiJson("/api/projects/create", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            project_dir: "runs/gui_smoke_test",
            pdb_id: "1KE6",
            preset: "smoke_test",
          }),
        });
        await refreshProjects(false);
        await loadProject(res.project_dir);
        switchView("pipeline");
        await triggerPipelineRun("smoke_test");
      } catch (err) {
        toast(`Smoke test launch failed: ${err.message}`, "err");
      }
    });

    $("#btn-toggle-preflight").addEventListener("click", loadPreflight);
    $("#btn-close-preflight").addEventListener("click", () =>
      $("#preflight-panel").classList.add("hidden")
    );
    $("#btn-refresh-dashboard").addEventListener("click", () => {
      refreshProjects(false);
      if (state.projectDir) loadProject(state.projectDir);
    });
    $("#btn-dash-goto-pipeline").addEventListener("click", () => switchView("pipeline"));
    $("#btn-dash-goto-3d").addEventListener("click", () => switchView("pose3d"));

    // Pipeline Studio controls, Readiness Pills & Unsaved Tracking
    $("#btn-dismiss-qs")?.addEventListener("click", () =>
      $("#quickstart-banner")?.classList.add("hidden")
    );
    $("#btn-dismiss-error")?.addEventListener("click", clearPipelineError);
    $("#btn-clear-log")?.addEventListener("click", () => {
      const term = $("#log-terminal");
      if (term) term.textContent = "Console cleared.";
    });
    $("#ready-pdb")?.addEventListener("click", () => {
      switchStageTab(1);
      $("#s1-pdb_id")?.focus();
    });
    $("#ready-smi")?.addEventListener("click", () => {
      switchStageTab(2);
      $("#s2-block_smi_path")?.focus();
    });
    $("#ready-preset")?.addEventListener("click", () => {
      switchStageTab(3);
      $("#s3-num_steps")?.focus();
    });
    $("#ready-disk")?.addEventListener("click", () => refreshHardware());
    $("#ready-ckpt")?.addEventListener("click", () => switchStageTab(3));
    $("#btn-finish-from-ckpt")?.addEventListener("click", (e) => {
      const stepVal = state.stage3Checkpoint?.step ?? "?";
      const ok = window.confirm(
        `Skip remaining GFlowNet training steps and finish Stage 3 by sampling directly from Step ${stepVal} (latest.ckpt), then run Stages 4 and 5?`
      );
      if (!ok) return;
      triggerPipelineRun("resume", null, e.currentTarget, {
        sampleOnlyFromCheckpoint: true,
      });
    });
    $("#btn-verify-smi")?.addEventListener("click", () => verifySmiFile(false));
    $("#s4-novelty_source_mode")?.addEventListener("change", () => {
      syncNoveltySourceUI();
      const box = $("#chembl-verify-status");
      if (box) box.classList.add("hidden");
    });
    $("#btn-verify-chembl")?.addEventListener("click", verifyChemblTarget);

    // Track unsaved edits across Pipeline Studio inputs
    $("#view-pipeline")?.addEventListener("input", (ev) => {
      if (ev.target?.id === "chk-log-autoscroll") return;
      setUnsaved(true);
      updateReadinessChecklist();
    });
    $("#view-pipeline")?.addEventListener("change", (ev) => {
      if (ev.target?.id === "chk-log-autoscroll") return;
      setUnsaved(true);
      updateReadinessChecklist();
    });

    $$(".pill-btn").forEach((b) =>
      b.addEventListener("click", () => applyPresetToForm(b.dataset.preset))
    );
    $("#btn-save-config").addEventListener("click", () => saveCurrentConfig(false));
    $("#btn-inspect-pdb").addEventListener("click", inspectPdb);
    $("#btn-run-full").addEventListener("click", (e) =>
      triggerPipelineRun("full", null, e.currentTarget)
    );
    $("#btn-run-resume").addEventListener("click", (e) =>
      triggerPipelineRun("resume", null, e.currentTarget)
    );
    $("#btn-run-active-stage").addEventListener("click", (e) =>
      triggerPipelineRun("stage", state.activeStageTab, e.currentTarget)
    );
    $("#btn-cancel-run").addEventListener("click", async (e) => {
      const btn = e.currentTarget;
      btn.disabled = true;
      btn.textContent = "⏳ Saving Checkpoint...";
      toast(
        "Requesting graceful pause (allowing up to 30s to save Stage 3 checkpoint)...",
        "info"
      );
      try {
        await apiJson("/api/pipeline/cancel", { method: "POST" });
        toast("Pipeline paused cleanly.", "info");
      } catch (err) {
        showPipelineError(`Stop failed: ${err.message}`);
      } finally {
        btn.textContent = "■ Stop Run";
      }
    });

    // External ADMET CSV dropzone
    const dz = $("#admet-dropzone");
    const fi = $("#admet-file-input");
    const uploadAdmet = async (file) => {
      if (!file || !state.projectDir) return;
      const fd = new FormData();
      fd.append("project_dir", state.projectDir);
      fd.append("file", file);
      try {
        const res = await apiJson("/api/stage4/upload-admet", {
          method: "POST",
          body: fd,
        });
        $("#admet-uploaded-label").textContent = `Linked: ${res.filename}`;
        toast(`Uploaded ${res.filename} & updated run_config.yaml`, "ok");
      } catch (err) {
        toast(`Upload failed: ${err.message}`, "err");
      }
    };
    dz.addEventListener("click", () => fi.click());
    fi.addEventListener("change", () => uploadAdmet(fi.files[0]));
    dz.addEventListener("dragover", (e) => {
      e.preventDefault();
      dz.classList.add("dragover");
    });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      uploadAdmet(e.dataTransfer.files[0]);
    });
    $("#btn-dl-admet-smi").addEventListener("click", () => triggerDownload("admet_smi"));
    $("#btn-dl-swiss-smi").addEventListener("click", () => triggerDownload("swiss_smi"));

    // Multi-engine docking selector & Stage 5 consensus bindings
    $("#cfg-primary_engine")?.addEventListener("change", () => {
      syncDockingEngineUI(true);
      setUnsaved(true);
    });
    $$("input[name='s5-consensus-eng']").forEach((chk) =>
      chk.addEventListener("change", () => {
        if (chk.value === "unidock_vinardo" && $("#s5-run_vinardo")) {
          $("#s5-run_vinardo").checked = chk.checked;
        }
        syncDockingEngineUI(false);
        setUnsaved(true);
      })
    );
    $("#s5-run_vinardo")?.addEventListener("change", () => {
      const vChk = $("#s5-eng-unidock_vinardo");
      if (vChk) vChk.checked = $("#s5-run_vinardo").checked;
    });
    $("#btn-browse-oedu")?.addEventListener("click", () => {
      const cur = ($("#dock-openeye_oedu_path")?.value || "").trim();
      openFileBrowser({
        mode: "oedu",
        initialPath: cur && cur.startsWith("/") ? cur : "",
        title: "Select Prebuilt OpenEye Receptor (.oedu)",
        onSelect: (chosenFile) => {
          $("#dock-openeye_oedu_path").value = chosenFile;
          setUnsaved(true);
          toast(`Selected .oedu receptor: ${chosenFile.split("/").pop()}`, "ok");
        },
      });
    });

    // 3D Pose Studio controls (engine tabs are wired dynamically in renderPoseEngineTabs)
    renderPoseEngineTabs();
    $$(".view-mode-btn").forEach((b) =>
      b.addEventListener("click", () => setPoseViewMode(b.dataset.poseView))
    );
    $("#btn-dl-2d-svg")?.addEventListener("click", () => {
      if (!state.projectDir || !state.selectedMolId) return;
      window.location.href = build2DInteractionUrl(state.selectedMolId, "svg", false);
    });
    $("#btn-dl-2d-png")?.addEventListener("click", () => {
      if (!state.projectDir || !state.selectedMolId) return;
      window.location.href = build2DInteractionUrl(state.selectedMolId, "png", false);
    });

    $("#btn-mode-prev").addEventListener("click", () => selectMode(state.mode - 1));
    $("#btn-mode-next").addEventListener("click", () => selectMode(state.mode + 1));
    $("#chk-polar-lines")?.addEventListener("change", () =>
      drawInteractionGraphics(state.activeContacts?.interactions_3d || [])
    );
    $("#chk-hydro-lines")?.addEventListener("change", () =>
      drawInteractionGraphics(state.activeContacts?.interactions_3d || [])
    );
    $("#sel-rec-style").addEventListener("change", () => applyReceptorAndRefStyles(false));
    $("#chk-pocket-sticks").addEventListener("change", () => applyReceptorAndRefStyles(false));
    $("#chk-pocket-labels").addEventListener("change", () => applyReceptorAndRefStyles(false));
    $("#chk-show-ref").addEventListener("change", () => applyReceptorAndRefStyles(false));
    $("#chk-show-box").addEventListener("change", syncDockingBoxShape);
    $("#btn-zoom-pocket").addEventListener("click", zoomToPocket);
    $("#btn-reset-cam").addEventListener("click", () => {
      if (state.scene.viewer) state.scene.viewer.zoomTo({}, 350);
    });
    $("#btn-spin-toggle").addEventListener("click", () => {
      if (!state.scene.viewer) return;
      state.scene.spinning = !state.scene.spinning;
      state.scene.viewer.spin(state.scene.spinning ? "y" : false);
    });
    $("#btn-bg-toggle").addEventListener("click", () => {
      if (!state.scene.viewer) return;
      state.scene.whiteBg = !state.scene.whiteBg;
      state.scene.viewer.setBackgroundColor(state.scene.whiteBg ? "#ffffff" : "#070d19");
      $("#btn-bg-toggle").textContent = state.scene.whiteBg ? "☾ Dark BG" : "☀ White BG";
      applyReceptorAndRefStyles(false);
      drawInteractionGraphics(state.activeContacts?.interactions_3d || []);
    });
    $("#btn-snapshot-png").addEventListener("click", () => {
      if (!state.scene.viewer) return;
      const uri = state.scene.viewer.pngURI();
      const a = document.createElement("a");
      a.href = uri;
      a.download = `${state.selectedMolId || "pose"}_${state.engine}_m${state.mode}.png`;
      a.click();
    });

    // Keyboard ← / → instant pose stepping & Escape closes lightbox
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeLightbox();
        return;
      }
      if (state.activeView !== "pose3d") return;
      if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        selectMode(state.mode - 1);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        selectMode(state.mode + 1);
      }
    });

    // Leaderboard sorting & filtering
    $$("#leaderboard-table th[data-sort]").forEach((th) =>
      th.addEventListener("click", () => {
        const col = th.dataset.sort;
        if (state.sortCol === col) state.sortAsc = !state.sortAsc;
        else {
          state.sortCol = col;
          state.sortAsc = true;
        }
        renderLeaderboard(state.projectData?.consensus_docking || []);
      })
    );
    $("#leaderboard-search").addEventListener("input", () =>
      renderLeaderboard(state.projectData?.consensus_docking || [])
    );

    // Reports & Export
    $("#btn-gen-docx").addEventListener("click", async () => {
      if (!state.projectDir) {
        toast("Open a project first.", "err");
        return;
      }
      $("#docx-status-box").textContent = "Generating publication Word report (.docx) & BibTeX...";
      try {
        const res = await apiJson("/api/report/docx", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            project_dir: state.projectDir,
            title: $("#rep-title").value.trim() || null,
            author: $("#rep-author").value.trim() || null,
            affiliation: $("#rep-affiliation").value.trim() || null,
          }),
        });
        $("#docx-status-box").innerHTML = `<strong>Generated!</strong> final_report.docx (${res.docx_size_kb} KB) &amp; references.bib (${res.bib_size_kb} KB).`;
        toast("Generated final_report.docx and references.bib!", "ok");
        await loadProject(state.projectDir);
      } catch (err) {
        $("#docx-status-box").textContent = `Error: ${err.message}`;
        toast(`DOCX generation failed: ${err.message}`, "err");
      }
    });

    $$(".dl-card").forEach((b) =>
      b.addEventListener("click", () => triggerDownload(b.dataset.dl))
    );

    $("#btn-close-lightbox")?.addEventListener("click", closeLightbox);
    $("#figure-lightbox")?.addEventListener("click", (e) => {
      if (e.target === e.currentTarget) closeLightbox();
    });

    $("#btn-gen-figs")?.addEventListener("click", (e) =>
      regenerateAllFigures(e.currentTarget)
    );
    $("#btn-results-gen-figs")?.addEventListener("click", (e) =>
      regenerateAllFigures(e.currentTarget)
    );
    const dlFigsZip = () => {
      if (!state.projectDir) return;
      window.location.href = `/api/figures/bundle.zip?project_dir=${encodeURIComponent(
        state.projectDir
      )}`;
    };
    $("#btn-dl-figs-zip")?.addEventListener("click", dlFigsZip);
    $("#btn-results-dl-zip")?.addEventListener("click", dlFigsZip);

    $("#btn-render-pymol")?.addEventListener("click", async (e) => {
      if (!state.projectDir) return;
      const btn = e.currentTarget;
      btn.disabled = true;
      btn.textContent = "⏳ Rendering PyMOL...";
      try {
        const res = await apiJson("/api/figures/pymol-snapshots", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ project_dir: state.projectDir }),
        });
        const nOk = (res.rendered || []).length;
        const nSk = (res.skipped || []).length;
        toast(
          res.error
            ? `PyMOL: ${res.error}`
            : `Rendered ${nOk} PyMOL 3D snapshot(s)${nSk ? ` (${nSk} skipped)` : ""}.`,
          nOk > 0 ? "ok" : "info"
        );
      } catch (err) {
        toast(`PyMOL snapshot error: ${err.message}`, "err");
      } finally {
        btn.disabled = false;
        btn.textContent = "📷 Render 3D PyMOL Snapshots";
      }
    });

    $("#btn-open-pymol").addEventListener("click", async () => {
      try {
        await apiJson("/api/pymol/open", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ project_dir: state.projectDir }),
        });
        toast("Launched PyMOL with visualize_top_leads.pml", "ok");
      } catch (err) {
        toast(`PyMOL launch failed: ${err.message}`, "err");
      }
    });

    // Visual File & Folder Browser triggers
    $("#btn-browse-proj-dir")?.addEventListener("click", () => {
      const cur = ($("#new-proj-dir")?.value || "").trim();
      const start =
        cur && cur.startsWith("/")
          ? cur
          : localStorage.getItem("rxnforge_last_proj_dir") ||
            localStorage.getItem("rxnflow_last_proj_dir") ||
            "";
      openFileBrowser({
        mode: "dir",
        initialPath: start,
        title: "Choose or Create Project Directory",
        onSelect: (chosenPath) => {
          $("#new-proj-dir").value = chosenPath;
          try {
            localStorage.setItem("rxnforge_last_proj_dir", chosenPath);
          } catch {
            /* ignore */
          }
          toast(`Selected project folder: ${chosenPath}`, "ok");
        },
      });
    });

    $("#btn-browse-smi")?.addEventListener("click", () => {
      const cur = ($("#s2-block_smi_path")?.value || "").trim();
      const start =
        localStorage.getItem("rxnforge_last_smi_dir") ||
        localStorage.getItem("rxnflow_last_smi_dir") ||
        (cur && cur.startsWith("/") ? cur : "");
      openFileBrowser({
        mode: "smi",
        initialPath: start,
        title: "Select Building-Block Catalog (.smi)",
        onSelect: async (chosenFile, parentDir) => {
          $("#s2-block_smi_path").value = chosenFile;
          try {
            if (parentDir) localStorage.setItem("rxnforge_last_smi_dir", parentDir);
          } catch {
            /* ignore */
          }
          setUnsaved(true);
          await verifySmiFile(false);
        },
      });
    });

    $("#btn-browse-actives")?.addEventListener("click", () => {
      const cur = ($("#s4-known_actives_path")?.value || "").trim();
      openFileBrowser({
        mode: "actives",
        initialPath: cur && cur.startsWith("/") ? cur : "",
        title: "Select Local Known Actives File (.smi / .sdf)",
        onSelect: (chosenFile) => {
          $("#s4-known_actives_path").value = chosenFile;
          setUnsaved(true);
          toast(`Selected known actives file: ${chosenFile.split("/").pop()}`, "ok");
        },
      });
    });

    $("#btn-close-fs")?.addEventListener("click", closeFileBrowser);
    $("#btn-fs-cancel")?.addEventListener("click", closeFileBrowser);
    $("#fs-browser-modal")?.addEventListener("click", (e) => {
      if (e.target === e.currentTarget) closeFileBrowser();
    });
    $("#fs-filter-input")?.addEventListener("input", () => renderFsEntries());
    $("#btn-fs-mkdir")?.addEventListener("click", createFsSubfolder);
    $("#fs-new-folder-name")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        createFsSubfolder();
      }
    });
    $("#btn-fs-confirm")?.addEventListener("click", confirmFileBrowserSelection);

    // About & Cite modal
    $("#btn-open-about")?.addEventListener("click", openAboutModal);
    $("#btn-close-about")?.addEventListener("click", () =>
      $("#about-modal")?.classList.add("hidden")
    );
    $("#about-modal")?.addEventListener("click", (e) => {
      if (e.target === e.currentTarget) $("#about-modal")?.classList.add("hidden");
    });
    $("#btn-copy-summary")?.addEventListener("click", () =>
      copyTextToClipboard($("#about-summary-text")?.textContent || "", "Software summary")
    );
    $("#btn-copy-bibtex")?.addEventListener("click", () =>
      copyTextToClipboard($("#about-bibtex-text")?.textContent || "", "BibTeX citations")
    );
  }

  // ------------------------------------------------------------------
  // Visual File & Folder Browser Modal Controller
  // ------------------------------------------------------------------
  const fsState = {
    mode: "dir",
    currentPath: "",
    selectedPath: "",
    selectedIsDir: true,
    data: null,
    onSelect: null,
  };

  function closeFileBrowser() {
    $("#fs-browser-modal")?.classList.add("hidden");
  }

  async function openFileBrowser({ mode = "dir", initialPath = "", title = "", onSelect }) {
    fsState.mode = mode;
    fsState.onSelect = onSelect;
    fsState.selectedPath = "";
    fsState.selectedIsDir = mode === "dir";
    const titleEl = $("#fs-modal-title");
    if (titleEl) titleEl.textContent = title || "Browse Files & Folders";
    const confirmBtn = $("#btn-fs-confirm");
    if (confirmBtn) {
      confirmBtn.textContent = mode === "dir" ? "Select This Folder" : "Select File";
    }
    $("#fs-mkdir-bar")?.classList.toggle("hidden", mode !== "dir");
    const filt = $("#fs-filter-input");
    if (filt) filt.value = "";
    $("#fs-browser-modal")?.classList.remove("hidden");
    await navigateFsBrowser(initialPath);
  }

  async function navigateFsBrowser(targetPath) {
    const listEl = $("#fs-entries-list");
    if (listEl) listEl.innerHTML = `<div class="empty-state">Loading folder…</div>`;
    try {
      const q = new URLSearchParams({ mode: fsState.mode });
      if (targetPath) q.set("path", targetPath);
      const data = await apiJson(`/api/fs/browse?${q.toString()}`);
      fsState.data = data;
      fsState.currentPath = data.current_path;
      fsState.selectedPath = fsState.mode === "dir" ? data.current_path : "";
      fsState.selectedIsDir = fsState.mode === "dir";

      const noteEl = $("#fs-note");
      if (noteEl) {
        noteEl.textContent = data.note || "";
        noteEl.classList.toggle("hidden", !data.note);
      }

      // Render quick-jump roots sidebar
      const rootsEl = $("#fs-quick-roots");
      if (rootsEl) {
        const iconFor = (k) =>
          k === "drive" ? "💾" : k === "home" ? "🏠" : k === "catalog" ? "🧪" : "📂";
        rootsEl.innerHTML = (data.quick_roots || [])
          .map((r) => {
            const active = data.current_path.startsWith(r.path) ? "active" : "";
            return `<button class="fs-root-btn ${active}" type="button" data-root="${escHtml(r.path)}" title="${escHtml(r.path)}">
              <span class="fs-root-label">${iconFor(r.kind)} ${escHtml(r.label)}</span>
              <span class="fs-root-meta">${r.free_gb} GB free</span>
            </button>`;
          })
          .join("");
        $$(".fs-root-btn").forEach((b) =>
          b.addEventListener("click", () => navigateFsBrowser(b.dataset.root))
        );
      }

      // Render clickable breadcrumbs
      const bcEl = $("#fs-breadcrumbs");
      if (bcEl) {
        bcEl.innerHTML = (data.breadcrumbs || [])
          .map(
            (c, idx) =>
              `${idx > 0 ? '<span class="fs-crumb-sep">/</span>' : ""}<button class="fs-crumb-btn" type="button" data-crumb="${escHtml(c.path)}">${escHtml(c.name)}</button>`
          )
          .join("");
        $$(".fs-crumb-btn").forEach((b) =>
          b.addEventListener("click", () => navigateFsBrowser(b.dataset.crumb))
        );
      }

      renderFsEntries();
      updateFsFooterPreview();
    } catch (err) {
      if (listEl) {
        listEl.innerHTML = `<div class="empty-state">Error: ${escHtml(err.message)}</div>`;
      }
    }
  }

  function renderFsEntries() {
    const listEl = $("#fs-entries-list");
    const data = fsState.data;
    if (!listEl || !data) return;
    const q = ($("#fs-filter-input")?.value || "").trim().toLowerCase();
    const rows = [];
    if (data.parent_path) {
      rows.push(
        `<div class="fs-entry-row" data-kind="up" data-path="${escHtml(data.parent_path)}">
          <span class="fs-entry-name">⬆ .. (Parent folder)</span>
          <span class="fs-col-size">—</span>
          <span class="fs-col-mod">—</span>
        </div>`
      );
    }
    for (const d of data.directories || []) {
      if (q && !d.name.toLowerCase().includes(q)) continue;
      const sel = fsState.selectedPath === d.path ? "selected" : "";
      rows.push(
        `<div class="fs-entry-row ${sel}" data-kind="dir" data-path="${escHtml(d.path)}">
          <span class="fs-entry-name">📁 ${escHtml(d.name)}</span>
          <span class="fs-col-size">Folder</span>
          <span class="fs-col-mod">${escHtml(d.modified || "")}</span>
        </div>`
      );
    }
    for (const f of data.files || []) {
      if (q && !f.name.toLowerCase().includes(q)) continue;
      const sel = fsState.selectedPath === f.path ? "selected" : "";
      rows.push(
        `<div class="fs-entry-row ${sel}" data-kind="file" data-path="${escHtml(f.path)}">
          <span class="fs-entry-name">📄 ${escHtml(f.name)}</span>
          <span class="fs-col-size">${escHtml(f.size_human || "")}</span>
          <span class="fs-col-mod">${escHtml(f.modified || "")}</span>
        </div>`
      );
    }
    listEl.innerHTML =
      rows.join("") || `<div class="empty-state">No matching folders or files here.</div>`;

    $$(".fs-entry-row").forEach((row) => {
      row.addEventListener("click", () => {
        const kind = row.dataset.kind;
        const p = row.dataset.path;
        if (kind === "up") {
          navigateFsBrowser(p);
          return;
        }
        $$(".fs-entry-row").forEach((r) => r.classList.remove("selected"));
        row.classList.add("selected");
        if (kind === "dir") {
          if (fsState.mode === "dir") {
            fsState.selectedPath = p;
            fsState.selectedIsDir = true;
          }
        } else {
          fsState.selectedPath = p;
          fsState.selectedIsDir = false;
        }
        updateFsFooterPreview();
      });
      row.addEventListener("dblclick", () => {
        const kind = row.dataset.kind;
        const p = row.dataset.path;
        if (kind === "dir" || kind === "up") {
          navigateFsBrowser(p);
        } else if (kind === "file") {
          fsState.selectedPath = p;
          fsState.selectedIsDir = false;
          confirmFileBrowserSelection();
        }
      });
    });
  }

  function updateFsFooterPreview() {
    const prev = $("#fs-selected-preview");
    const confirmBtn = $("#btn-fs-confirm");
    if (fsState.mode === "dir") {
      const target = fsState.selectedPath || fsState.currentPath;
      if (prev) prev.textContent = target || "—";
      if (confirmBtn) confirmBtn.disabled = !target;
    } else {
      const ok = Boolean(fsState.selectedPath && !fsState.selectedIsDir);
      if (prev) prev.textContent = ok ? fsState.selectedPath : "Double-click a folder to enter or select a file";
      if (confirmBtn) confirmBtn.disabled = !ok;
    }
  }

  async function createFsSubfolder() {
    const inp = $("#fs-new-folder-name");
    const name = (inp?.value || "").trim();
    if (!name || !fsState.currentPath) {
      toast("Enter a new folder name first.", "info");
      return;
    }
    try {
      const res = await apiJson("/api/fs/mkdir", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ parent_path: fsState.currentPath, folder_name: name }),
      });
      if (inp) inp.value = "";
      toast(`Created folder: ${res.name}`, "ok");
      await navigateFsBrowser(res.path);
    } catch (err) {
      toast(`Could not create folder: ${err.message}`, "err");
    }
  }

  function confirmFileBrowserSelection() {
    const chosen =
      fsState.mode === "dir"
        ? fsState.selectedPath || fsState.currentPath
        : fsState.selectedPath;
    if (!chosen) return;
    if (fsState.mode !== "dir" && fsState.selectedIsDir) return;
    const cb = fsState.onSelect;
    const parentDir = fsState.currentPath;
    closeFileBrowser();
    if (typeof cb === "function") cb(chosen, parentDir);
  }

  // ------------------------------------------------------------------
  // About & How-to-Cite Modal
  // ------------------------------------------------------------------
  let aboutLoaded = false;

  async function openAboutModal() {
    $("#about-modal")?.classList.remove("hidden");
    if (aboutLoaded) return;
    try {
      const data = await apiJson("/api/about");
      aboutLoaded = true;
      const vLine = $("#about-version-line");
      if (vLine) {
        const orcidHtml = data.author_orcid
          ? ` · <a href="${escHtml(data.author_orcid)}" target="_blank" rel="noopener">ORCID</a>`
          : "";
        const doiHtml = data.doi
          ? ` · <a href="https://doi.org/${escHtml(data.doi)}" target="_blank" rel="noopener">DOI: ${escHtml(data.doi)}</a>`
          : "";
        vLine.innerHTML =
          `RxnForge v${escHtml(data.version)} · Synthesis-Aware De Novo Drug Design Workbench` +
          orcidHtml +
          doiHtml;
      }
      const grid = $("#about-tools-grid");
      if (grid) {
        grid.innerHTML = (data.tools || [])
          .map(
            (t) =>
              `<div class="about-tool-chip"><strong>${escHtml(t.name)}</strong><span class="muted">${escHtml(t.version)}</span></div>`
          )
          .join("");
      }
      $("#about-summary-text").textContent = data.software_summary || "";
      $("#about-bibtex-text").textContent = data.bibtex || "";
    } catch (err) {
      $("#about-summary-text").textContent = `Could not load version info: ${err.message}`;
    }
  }

  async function copyTextToClipboard(text, label) {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      toast(`Copied ${label} to clipboard!`, "ok");
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
      toast(`Copied ${label} to clipboard!`, "ok");
    }
  }

  async function init() {
    wireEvents();
    await Promise.all([refreshHardware(), refreshDockingEngines()]);
    setInterval(refreshHardware, 5000);

    try {
      const h = await apiJson("/api/health");
      $("#version-badge").textContent = `v${h.version} · Workbench`;
      if (h.default_project_dir) {
        await refreshProjects(false);
        await loadProject(h.default_project_dir);
      } else {
        await refreshProjects(true);
      }
    } catch (err) {
      toast(`Backend connection failed: ${err.message}`, "err");
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
