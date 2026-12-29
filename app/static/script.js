(() => {
  "use strict";
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const yearEl = document.getElementById("year");
  if (yearEl) yearEl.textContent = String(new Date().getFullYear());

  const navToggle = document.querySelector(".nav-toggle");
  const navMenu = document.getElementById("navMenu");
  if (navToggle && navMenu) {
    navToggle.addEventListener("click", () => {
      const expanded = navToggle.getAttribute("aria-expanded") === "true";
      navToggle.setAttribute("aria-expanded", String(!expanded));
      navMenu.classList.toggle("is-open", !expanded);
    });
  }

  const pointer = { x: -100, y: -100, nx: 0, ny: 0 };
  const cursorState = { x: -100, y: -100 };
  let scrollY = window.scrollY;
  let rafId = null;

  const cursorGlow = document.querySelector(".cursor-glow");
  const billboard = document.getElementById("heroBillboard");
  const parallaxLayers = Array.from(document.querySelectorAll(".parallax-layer"));
  const tiltCards = Array.from(document.querySelectorAll(".tilt-card"));
  const magneticBtns = Array.from(document.querySelectorAll(".magnetic"));

  window.addEventListener("pointermove", (e) => {
    pointer.x = e.clientX;
    pointer.y = e.clientY;
    pointer.nx = (e.clientX / Math.max(window.innerWidth, 1)) * 2 - 1;
    pointer.ny = (e.clientY / Math.max(window.innerHeight, 1)) * 2 - 1;
    if (billboard && !reducedMotion) {
      const rect = billboard.getBoundingClientRect();
      const gx = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * 100;
      const gy = ((e.clientY - rect.top) / Math.max(rect.height, 1)) * 100;
      billboard.style.setProperty("--glow-x", `${gx.toFixed(1)}%`);
      billboard.style.setProperty("--glow-y", `${gy.toFixed(1)}%`);
    }
  }, { passive: true });

  window.addEventListener("scroll", () => { scrollY = window.scrollY; }, { passive: true });

  if (cursorGlow && !reducedMotion) {
    document.querySelectorAll("a, button, .flip-card, .drop-zone, .hiw-node-btn").forEach((el) => {
      el.addEventListener("pointerenter", () => cursorGlow.classList.add("is-hovering"));
      el.addEventListener("pointerleave", () => cursorGlow.classList.remove("is-hovering"));
    });
  }

  if (!reducedMotion) {
    tiltCards.forEach((card) => {
      card.addEventListener("pointermove", (e) => {
        const rect = card.getBoundingClientRect();
        const px = (e.clientX - rect.left) / Math.max(rect.width, 1);
        const py = (e.clientY - rect.top) / Math.max(rect.height, 1);
        const rotY = (px - 0.5) * 14;
        const rotX = (0.5 - py) * 14;
        card.style.transform = `perspective(1000px) rotateX(${rotX.toFixed(2)}deg) rotateY(${rotY.toFixed(2)}deg)`;
        card.style.setProperty("--gx", `${(px * 100).toFixed(1)}%`);
        card.style.setProperty("--gy", `${(py * 100).toFixed(1)}%`);
      });
      card.addEventListener("pointerleave", () => { card.style.transform = ""; });
    });

    magneticBtns.forEach((btn) => {
      btn.addEventListener("pointermove", (e) => {
        const rect = btn.getBoundingClientRect();
        const dx = (e.clientX - (rect.left + rect.width / 2)) * 0.22;
        const dy = (e.clientY - (rect.top + rect.height / 2)) * 0.22;
        btn.style.transform = `translate3d(${dx.toFixed(1)}px, ${dy.toFixed(1)}px, 0)`;
      });
      btn.addEventListener("pointerleave", () => { btn.style.transform = ""; });
    });
  }

  function tick() {
    if (!reducedMotion) {
      if (cursorGlow) {
        cursorState.x += (pointer.x - cursorState.x) * 0.18;
        cursorState.y += (pointer.y - cursorState.y) * 0.18;
        cursorGlow.style.transform = `translate3d(${(cursorState.x - 12).toFixed(1)}px, ${(cursorState.y - 12).toFixed(1)}px, 0)`;
      }
      if (billboard) {
        const rotY = Math.max(-10, Math.min(10, pointer.nx * 10));
        const rotX = Math.max(-10, Math.min(10, -pointer.ny * 10));
        billboard.style.transform = `rotateX(${rotX.toFixed(2)}deg) rotateY(${rotY.toFixed(2)}deg)`;
      }
      parallaxLayers.forEach((layer) => {
        const depth = Number(layer.dataset.depth || 0.2);
        const tx = -pointer.nx * depth * 28;
        const ty = -pointer.ny * depth * 20 - scrollY * depth * 0.14;
        layer.style.transform = `translate3d(${tx.toFixed(1)}px, ${ty.toFixed(1)}px, 0)`;
      });
    }
    rafId = window.requestAnimationFrame(tick);
  }
  rafId = window.requestAnimationFrame(tick);

  const revealEls = document.querySelectorAll(".reveal-3d");
  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("is-visible");
          io.unobserve(entry.target);
        }
      });
    }, { threshold: 0.14 });
    revealEls.forEach((el) => io.observe(el));
  } else {
    revealEls.forEach((el) => el.classList.add("is-visible"));
  }

  const counters = document.querySelectorAll(".counter");
  if (counters.length && "IntersectionObserver" in window) {
    const counterObserver = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        const el = entry.target;
        const target = Number(el.dataset.target || 0);
        const suffix = el.dataset.suffix || "";
        const duration = reducedMotion ? 0 : 950;
        const start = performance.now();
        function step(now) {
          const p = duration === 0 ? 1 : Math.min(1, (now - start) / duration);
          const val = Math.round(target * (1 - Math.pow(1 - p, 3)));
          el.textContent = `${val}${suffix}`;
          if (p < 1) requestAnimationFrame(step);
        }
        requestAnimationFrame(step);
        counterObserver.unobserve(el);
      });
    }, { threshold: 0.3 });
    counters.forEach((c) => counterObserver.observe(c));
  }

  /* How It Works pipeline: staggered node glow, connector draw, and tap/toggle flip cards */
  (() => {
    const flowStage = document.querySelector(".page-how-it-works .hiw-flow-stage");
    const nodes = Array.from(document.querySelectorAll(".page-how-it-works .hiw-node"));
    if (!flowStage || !nodes.length) return;

    const lightNodes = () => {
      flowStage.classList.add("is-visible");
      nodes.forEach((node, idx) => {
        const delay = reducedMotion ? 0 : idx * 120;
        window.setTimeout(() => node.classList.add("is-lit"), delay);
      });
    };

    if (reducedMotion || !("IntersectionObserver" in window)) {
      lightNodes();
    } else {
      const observer = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (entry.isIntersecting) {
              lightNodes();
              observer.disconnect();
            }
          });
        },
        { threshold: 0.15 }
      );
      observer.observe(flowStage);
    }

    nodes.forEach((node) => {
      const btn = node.querySelector(".hiw-node-btn");
      if (!btn) return;
      btn.addEventListener("click", () => {
        const willOpen = !node.classList.contains("is-open");
        nodes.forEach((other) => {
          other.classList.remove("is-open");
          const otherBtn = other.querySelector(".hiw-node-btn");
          if (otherBtn) otherBtn.setAttribute("aria-expanded", "false");
        });
        if (willOpen) {
          node.classList.add("is-open");
          btn.setAttribute("aria-expanded", "true");
        }
      });
    });

    document.addEventListener("click", (e) => {
      if (!e.target.closest(".hiw-node")) {
        nodes.forEach((node) => {
          node.classList.remove("is-open");
          const btn = node.querySelector(".hiw-node-btn");
          if (btn) btn.setAttribute("aria-expanded", "false");
        });
      }
    });
  })();

  // Detector Mode Tabs & Demo Banner
  const demoBanner = document.getElementById("demoBanner");
  const tabTextMode = document.getElementById("tabTextMode");
  const tabShotMode = document.getElementById("tabShotMode");
  const textModePanel = document.getElementById("textModePanel");
  const shotModePanel = document.getElementById("shotModePanel");

  function setDemoBanner(isLive) {
    if (!demoBanner) return;
    if (isLive) {
      demoBanner.textContent = "Live backend connected: results come from the Flask ML pipeline.";
      demoBanner.style.borderColor = "rgba(56, 217, 150, 0.45)";
      demoBanner.style.background = "rgba(56, 217, 150, 0.1)";
      demoBanner.style.color = "var(--ok)";
    } else {
      demoBanner.textContent = "Demo mode: connect the backend to get real results";
    }
  }

  tabTextMode?.addEventListener("click", () => {
    tabTextMode.classList.add("active");
    tabShotMode?.classList.remove("active");
    tabTextMode.setAttribute("aria-selected", "true");
    tabShotMode?.setAttribute("aria-selected", "false");
    textModePanel?.classList.remove("hidden");
    shotModePanel?.classList.add("hidden");
  });

  tabShotMode?.addEventListener("click", () => {
    tabShotMode.classList.add("active");
    tabTextMode?.classList.remove("active");
    tabShotMode.setAttribute("aria-selected", "true");
    tabTextMode?.setAttribute("aria-selected", "false");
    shotModePanel?.classList.remove("hidden");
    textModePanel?.classList.add("hidden");
  });

  // Single Review Logic
  const detectorForm = document.getElementById("detectorForm");
  const reviewInput = document.getElementById("reviewInput");
  const charCount = document.getElementById("charCount");
  const errorMsg = document.getElementById("errorMsg");
  const analyseBtn = document.getElementById("analyseBtn");
  const loadingRingWrap = document.getElementById("loadingRingWrap");
  const resultCard = document.getElementById("resultCard");
  const resultLabel = document.getElementById("resultLabel");
  const resultConfidence = document.getElementById("resultConfidence");
  const confidenceFill = document.getElementById("confidenceFill");
  const resultExplanation = document.getElementById("resultExplanation");

  async function analyseReview(text) {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text })
    });
    if (!response.ok) throw new Error("Prediction request failed");
    return await response.json();
  }

  if (reviewInput && charCount) {
    const updateCounter = () => {
      const len = reviewInput.value.trim().length;
      charCount.textContent = `${len} / 40 characters`;
      if (len >= 40 && errorMsg) errorMsg.textContent = "";
    };
    reviewInput.addEventListener("input", updateCounter);
    updateCounter();
  }

  if (detectorForm && reviewInput) {
    detectorForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const text = reviewInput.value.trim();
      if (text.length < 40) {
        if (errorMsg) errorMsg.textContent = "Please enter at least 40 characters before analysing.";
        reviewInput.focus();
        return;
      }
      if (errorMsg) errorMsg.textContent = "";
      analyseBtn?.classList.add("is-loading");
      if (analyseBtn) analyseBtn.disabled = true;
      resultCard?.classList.add("hidden");
      loadingRingWrap?.classList.remove("hidden");

      try {
        const data = await analyseReview(text);
        setDemoBanner(true);
        const prob = Number(data.fake_probability ?? data.confidence ?? 0);
        const isFake = data.label === "Fake" || data.label === "Likely Fake" || data.isFake === true || prob >= 50;
        const confidence = Math.round(isFake ? Math.max(prob, 100 - prob) : Math.max(100 - prob, prob));
        const explanation = Array.isArray(data.signals) && data.signals.length
          ? data.signals.join(" · ")
          : (data.explanation || "Analysis complete.");

        if (resultLabel && resultConfidence && confidenceFill && resultExplanation && resultCard) {
          resultLabel.textContent = isFake ? "Likely Fake" : "Likely Genuine";
          resultLabel.className = `verdict-badge ${isFake ? "fake" : "genuine"}`;
          resultConfidence.textContent = `${confidence}%`;
          confidenceFill.style.background = isFake
            ? "linear-gradient(90deg, #ff2e4d, #ff6b9a)"
            : "linear-gradient(90deg, #1ea97c, #38d996)";
          confidenceFill.style.width = "0%";
          resultExplanation.textContent = explanation;
          resultCard.classList.remove("hidden");
          window.requestAnimationFrame(() => { confidenceFill.style.width = `${confidence}%`; });
        }
      } catch (_err) {
        setDemoBanner(false);
        if (errorMsg) errorMsg.textContent = "Backend unavailable. Connect Flask /api/predict for real results.";
      } finally {
        loadingRingWrap?.classList.add("hidden");
        analyseBtn?.classList.remove("is-loading");
        if (analyseBtn) analyseBtn.disabled = false;
      }
    });
  }

  document.querySelectorAll("#resultCard .feedback-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#resultCard .feedback-btn").forEach((b) => b.classList.remove("selected"));
      btn.classList.add("selected");
    });
  });

  // Screenshot Upload, Drag-Drop, Paste, Preview, and API Call
  const ALLOWED_TYPES = new Set(["image/png", "image/jpeg", "image/webp"]);
  const MAX_BYTES = 10 * 1024 * 1024;

  const dropZone = document.getElementById("dropZone");
  const shotFileInput = document.getElementById("shotFileInput");
  const previewBox = document.getElementById("previewBox");
  const previewImg = document.getElementById("previewImg");
  const previewName = document.getElementById("previewName");
  const previewSize = document.getElementById("previewSize");
  const removeShotBtn = document.getElementById("removeShotBtn");
  const shotErrorMsg = document.getElementById("shotErrorMsg");
  const analyseShotBtn = document.getElementById("analyseShotBtn");
  const shotProgress = document.getElementById("shotProgress");
  const shotResults = document.getElementById("shotResults");
  const extractedReviewsList = document.getElementById("extractedReviewsList");
  const downloadCsvBtn = document.getElementById("downloadCsvBtn");

  let selectedShotFile = null;
  let lastShotReviews = [];

  function setShotFile(file) {
    if (!shotErrorMsg) return;
    shotErrorMsg.textContent = "";
    if (!file) return;
    if (!ALLOWED_TYPES.has(file.type)) {
      shotErrorMsg.textContent = "Unsupported format. Use PNG, JPG, or WEBP.";
      return;
    }
    if (file.size > MAX_BYTES) {
      shotErrorMsg.textContent = "File exceeds the 10 MB limit.";
      return;
    }
    selectedShotFile = file;
    if (previewImg) previewImg.src = URL.createObjectURL(file);
    if (previewName) previewName.textContent = file.name || "pasted-screenshot.png";
    if (previewSize) previewSize.textContent = `${(file.size / (1024 * 1024)).toFixed(2)} MB`;
    previewBox?.classList.remove("hidden");
    if (analyseShotBtn) analyseShotBtn.disabled = false;
  }

  function clearShotFile() {
    selectedShotFile = null;
    if (shotFileInput) shotFileInput.value = "";
    if (previewImg && previewImg.src) URL.revokeObjectURL(previewImg.src);
    if (previewImg) previewImg.removeAttribute("src");
    previewBox?.classList.add("hidden");
    if (analyseShotBtn) analyseShotBtn.disabled = true;
    if (shotErrorMsg) shotErrorMsg.textContent = "";
  }

  dropZone?.addEventListener("click", () => shotFileInput?.click());
  dropZone?.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("is-dragover"); });
  dropZone?.addEventListener("dragleave", () => dropZone.classList.remove("is-dragover"));
  dropZone?.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("is-dragover");
    const file = e.dataTransfer?.files?.[0];
    if (file) setShotFile(file);
  });
  shotFileInput?.addEventListener("change", () => {
    const file = shotFileInput.files?.[0];
    if (file) setShotFile(file);
  });
  removeShotBtn?.addEventListener("click", clearShotFile);

  document.addEventListener("paste", (e) => {
    if (shotModePanel?.classList.contains("hidden")) return;
    const items = e.clipboardData?.items || [];
    for (const item of items) {
      if (item.type && ALLOWED_TYPES.has(item.type)) {
        const file = item.getAsFile();
        if (file) {
          setShotFile(file);
          break;
        }
      }
    }
  });

  function setStageProgress(activeIdx) {
    const items = Array.from(document.querySelectorAll("#shotProgress .stage-item"));
    items.forEach((el, idx) => {
      el.classList.remove("active", "done");
      if (idx < activeIdx) el.classList.add("done");
      else if (idx === activeIdx) el.classList.add("active");
    });
  }

  async function analyseScreenshot(file) {
    const formData = new FormData();
    formData.append("image", file);
    const response = await fetch("/api/analyse-screenshot", {
      method: "POST",
      body: formData
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "Screenshot analysis failed");
    return payload;
  }

  function renderScreenshotResults(data) {
    const reviews = Array.isArray(data.reviews) ? data.reviews : [];
    const overall = data.overall || { trust: "Medium", fake_percent: 0, avg_confidence: 0 };
    lastShotReviews = reviews;

    const fakePct = Number(overall.fake_percent ?? 0);
    const genuinePct = Math.max(0, 100 - fakePct);
    const avgConfPct = Math.round(Number(overall.avg_confidence ?? 0) * 100);

    const trustEl = document.getElementById("overallTrust");
    const fakePctEl = document.getElementById("overallFakePct");
    const avgConfEl = document.getElementById("overallAvgConf");
    const barGen = document.getElementById("barGenuine");
    const barFake = document.getElementById("barFake");
    const barLegend = document.getElementById("barLegend");

    if (trustEl) trustEl.textContent = String(overall.trust || "Medium");
    if (fakePctEl) fakePctEl.textContent = `${fakePct}%`;
    if (avgConfEl) avgConfEl.textContent = `${avgConfPct}%`;
    if (barGen) barGen.style.width = `${genuinePct}%`;
    if (barFake) barFake.style.width = `${fakePct}%`;
    if (barLegend) barLegend.textContent = `Likely Genuine: ${genuinePct}% · Likely Fake: ${fakePct}%`;

    if (extractedReviewsList) {
      extractedReviewsList.innerHTML = "";
      reviews.forEach((rev, i) => {
        const isFake = String(rev.label || "").toLowerCase().includes("fake");
        const confPct = Math.round(Number(rev.confidence ?? 0) * 100);
        const card = document.createElement("article");
        card.className = "review-item";
        card.innerHTML = `
          <div class="review-item-head">
            <span class="verdict-badge ${isFake ? "fake" : "genuine"}">${rev.label || "Likely Genuine"}</span>
            <span class="confidence-num">${confPct}%</span>
          </div>
          <p class="review-item-text"></p>
          <div class="confidence-track"><div class="confidence-fill" style="width:${confPct}%;background:${isFake ? "linear-gradient(90deg,#ff2e4d,#ff6b9a)" : "linear-gradient(90deg,#1ea97c,#38d996)"}"></div></div>
          <p class="review-item-reason"></p>
          <div class="feedback-row">
            <button type="button" class="feedback-btn" data-idx="${i}" data-verdict="correct">Correct</button>
            <button type="button" class="feedback-btn" data-idx="${i}" data-verdict="wrong">Wrong</button>
          </div>
        `;
        card.querySelector(".review-item-text").textContent = rev.text || "";
        card.querySelector(".review-item-reason").textContent = rev.reason || "";
        card.querySelectorAll(".feedback-btn").forEach((btn) => {
          btn.addEventListener("click", () => {
            card.querySelectorAll(".feedback-btn").forEach((b) => b.classList.remove("selected"));
            btn.classList.add("selected");
          });
        });
        extractedReviewsList.appendChild(card);
      });
    }
    shotResults?.classList.remove("hidden");
  }

  analyseShotBtn?.addEventListener("click", async () => {
    if (!selectedShotFile) return;
    if (shotErrorMsg) shotErrorMsg.textContent = "";
    shotResults?.classList.add("hidden");
    shotProgress?.classList.remove("hidden");
    if (analyseShotBtn) analyseShotBtn.disabled = true;
    analyseShotBtn?.classList.add("is-loading");

    setStageProgress(0);
    const t1 = window.setTimeout(() => setStageProgress(1), 400);
    const t2 = window.setTimeout(() => setStageProgress(2), 900);
    const t3 = window.setTimeout(() => setStageProgress(3), 1400);

    try {
      const data = await analyseScreenshot(selectedShotFile);
      setDemoBanner(true);
      setStageProgress(4);
      renderScreenshotResults(data);
    } catch (err) {
      setDemoBanner(false);
      if (shotErrorMsg) shotErrorMsg.textContent = err.message || "Could not analyse screenshot.";
    } finally {
      window.clearTimeout(t1);
      window.clearTimeout(t2);
      window.clearTimeout(t3);
      analyseShotBtn?.classList.remove("is-loading");
      if (analyseShotBtn) analyseShotBtn.disabled = !selectedShotFile;
    }
  });

  downloadCsvBtn?.addEventListener("click", () => {
    if (!lastShotReviews.length) return;
    const header = "text,label,confidence,reason";
    const rows = lastShotReviews.map((r) => [
      `"${String(r.text || "").replaceAll('"', '""')}"`,
      `"${String(r.label || "").replaceAll('"', '""')}"`,
      Number(r.confidence ?? 0),
      `"${String(r.reason || "").replaceAll('"', '""')}"`
    ].join(","));
    const blob = new Blob([[header, ...rows].join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "veritas_screenshot_report.csv";
    a.click();
    URL.revokeObjectURL(url);
  });

  window.addEventListener("pagehide", () => { if (rafId) window.cancelAnimationFrame(rafId); });
})();