const WORK_WIDTH = 240;
const WORK_HEIGHT = 180;
const DETECT_EVERY_N_FRAMES = 12;
const PERSON_COLOR = "#22c55e";
const REGION_COLOR = "#f59e0b";

const state = {
  stream: null,
  cameraRunning: false,
  segmentationRunning: false,
  trainingInProgress: false,
  frameFrozen: false,
  frozenFrameImageData: null,
  snapshotSequenceRunning: false,
  frameCounter: 0,
  adaptiveFrameCounter: 0,
  fps: 0,
  lastFrameTime: 0,
  rafId: 0,

  detector: null,
  detectorLoaded: false,
  detections: [],

  models: {
    som: null,
    kmeans: null
  },

  prevAssignments: {
    som: null,
    kmeans: null
  },

  activeSegmentation: {
    counts: [],
    regions: []
  },

  snapshotIndex: 0
};

const el = {};

document.addEventListener("DOMContentLoaded", init);

function init() {
  cacheElements();
  bindEvents();
  setupCanvases();
  renderEmptyState();
  updateAlgorithmText();
  setStatus("Ready.");
}

function cacheElements() {
  el.statusText = document.getElementById("statusText");
  el.algorithmText = document.getElementById("algorithmText");
  el.modelStateText = document.getElementById("modelStateText");
  el.detectorStateText = document.getElementById("detectorStateText");
  el.fpsText = document.getElementById("fpsText");

  el.algorithmSelect = document.getElementById("algorithmSelect");
  el.featureModeSelect = document.getElementById("featureModeSelect");
  el.somRowsInput = document.getElementById("somRowsInput");
  el.somColsInput = document.getElementById("somColsInput");
  el.kmeansKInput = document.getElementById("kmeansKInput");
  el.iterationsInput = document.getElementById("iterationsInput");
  el.learningRateInput = document.getElementById("learningRateInput");
  el.radiusInput = document.getElementById("radiusInput");
  el.trainFramesInput = document.getElementById("trainFramesInput");
  el.samplesPerFrameInput = document.getElementById("samplesPerFrameInput");
  el.overlayAlphaInput = document.getElementById("overlayAlphaInput");
  el.displayModeSelect = document.getElementById("displayModeSelect");
  el.smoothingSelect = document.getElementById("smoothingSelect");
  el.majorityFilterSelect = document.getElementById("majorityFilterSelect");
  el.temporalSmoothSelect = document.getElementById("temporalSmoothSelect");
  el.temporalWeightInput = document.getElementById("temporalWeightInput");
  el.adaptiveRetrainSelect = document.getElementById("adaptiveRetrainSelect");
  el.adaptiveRateInput = document.getElementById("adaptiveRateInput");
  el.regionMinSizeInput = document.getElementById("regionMinSizeInput");
  el.drawRegionBoxesSelect = document.getElementById("drawRegionBoxesSelect");
  el.objectDetectModeSelect = document.getElementById("objectDetectModeSelect");
  el.objectScoreInput = document.getElementById("objectScoreInput");
  el.mirrorSelect = document.getElementById("mirrorSelect");
  el.snapshotEveryInput = document.getElementById("snapshotEveryInput");

  el.startCameraBtn = document.getElementById("startCameraBtn");
  el.stopCameraBtn = document.getElementById("stopCameraBtn");
  el.loadDetectorBtn = document.getElementById("loadDetectorBtn");
  el.trainBtn = document.getElementById("trainBtn");
  el.toggleSegmentationBtn = document.getElementById("toggleSegmentationBtn");
  el.freezeFrameBtn = document.getElementById("freezeFrameBtn");
  el.resumeFrameBtn = document.getElementById("resumeFrameBtn");
  el.saveModelBtn = document.getElementById("saveModelBtn");
  el.loadModelBtn = document.getElementById("loadModelBtn");
  el.modelFileInput = document.getElementById("modelFileInput");
  el.startSequenceBtn = document.getElementById("startSequenceBtn");
  el.stopSequenceBtn = document.getElementById("stopSequenceBtn");
  el.clearGalleryBtn = document.getElementById("clearGalleryBtn");

  el.video = document.getElementById("video");
  el.originalCanvas = document.getElementById("originalCanvas");
  el.originalOverlayCanvas = document.getElementById("originalOverlayCanvas");
  el.segmentationCanvas = document.getElementById("segmentationCanvas");
  el.segmentationOverlayCanvas = document.getElementById("segmentationOverlayCanvas");
  el.compareCanvas = document.getElementById("compareCanvas");
  el.somMapCanvas = document.getElementById("somMapCanvas");
  el.kmeansCanvas = document.getElementById("kmeansCanvas");
  el.uMatrixCanvas = document.getElementById("uMatrixCanvas");
  el.errorChartCanvas = document.getElementById("errorChartCanvas");

  el.originalCtx = el.originalCanvas.getContext("2d", { willReadFrequently: true });
  el.originalOverlayCtx = el.originalOverlayCanvas.getContext("2d");
  el.segmentationCtx = el.segmentationCanvas.getContext("2d", { willReadFrequently: true });
  el.segmentationOverlayCtx = el.segmentationOverlayCanvas.getContext("2d");
  el.compareCtx = el.compareCanvas.getContext("2d");
  el.somMapCtx = el.somMapCanvas.getContext("2d");
  el.kmeansCtx = el.kmeansCanvas.getContext("2d");
  el.uMatrixCtx = el.uMatrixCanvas.getContext("2d");
  el.errorChartCtx = el.errorChartCanvas.getContext("2d");

  el.segmentationInfo = document.getElementById("segmentationInfo");
  el.runtimeSummary = document.getElementById("runtimeSummary");
  el.modelSummary = document.getElementById("modelSummary");
  el.detectionSummary = document.getElementById("detectionSummary");
  el.regionSummary = document.getElementById("regionSummary");
  el.regionTable = document.getElementById("regionTable");
  el.prototypeTable = document.getElementById("prototypeTable");
  el.snapshotGallery = document.getElementById("snapshotGallery");
  el.galleryInfo = document.getElementById("galleryInfo");
}

function bindEvents() {
  el.startCameraBtn.addEventListener("click", startCamera);
  el.stopCameraBtn.addEventListener("click", stopCamera);
  el.loadDetectorBtn.addEventListener("click", loadDetector);
  el.trainBtn.addEventListener("click", trainModelsFromFrames);
  el.toggleSegmentationBtn.addEventListener("click", toggleSegmentation);
  el.freezeFrameBtn.addEventListener("click", freezeFrame);
  el.resumeFrameBtn.addEventListener("click", resumeLive);
  el.saveModelBtn.addEventListener("click", saveModelJson);
  el.loadModelBtn.addEventListener("click", () => el.modelFileInput.click());
  el.modelFileInput.addEventListener("change", loadModelJson);

  el.startSequenceBtn.addEventListener("click", () => {
    state.snapshotSequenceRunning = true;
    updateGalleryInfo();
    setStatus("Snapshot sequence started.");
  });

  el.stopSequenceBtn.addEventListener("click", () => {
    state.snapshotSequenceRunning = false;
    updateGalleryInfo();
    setStatus("Snapshot sequence stopped.");
  });

  el.clearGalleryBtn.addEventListener("click", clearGallery);

  el.algorithmSelect.addEventListener("change", () => {
    updateAlgorithmText();
    redrawModelViews();
  });
}

function setupCanvases() {
  [el.originalCanvas, el.originalOverlayCanvas, el.segmentationCanvas, el.segmentationOverlayCanvas].forEach((canvas) => {
    canvas.width = WORK_WIDTH;
    canvas.height = WORK_HEIGHT;
  });

  el.compareCanvas.width = WORK_WIDTH * 2;
  el.compareCanvas.height = WORK_HEIGHT;

  state.workCanvas = document.createElement("canvas");
  state.workCanvas.width = WORK_WIDTH;
  state.workCanvas.height = WORK_HEIGHT;
  state.workCtx = state.workCanvas.getContext("2d", { willReadFrequently: true });
}

function renderEmptyState() {
  clearCanvas(el.originalCtx, el.originalCanvas);
  clearCanvas(el.originalOverlayCtx, el.originalOverlayCanvas);
  clearCanvas(el.segmentationCtx, el.segmentationCanvas);
  clearCanvas(el.segmentationOverlayCtx, el.segmentationOverlayCanvas);
  clearCanvas(el.compareCtx, el.compareCanvas);
  clearCanvas(el.somMapCtx, el.somMapCanvas);
  clearCanvas(el.kmeansCtx, el.kmeansCanvas);
  clearCanvas(el.uMatrixCtx, el.uMatrixCanvas);
  clearCanvas(el.errorChartCtx, el.errorChartCanvas);

  el.runtimeSummary.innerHTML = `<div class="empty-state">Camera not started.</div>`;
  el.modelSummary.innerHTML = `<div class="empty-state">No trained models.</div>`;
  el.detectionSummary.innerHTML = `<div class="empty-state">Detector not active.</div>`;
  el.regionSummary.innerHTML = `<div class="empty-state">No segmentation regions yet.</div>`;
  el.regionTable.innerHTML = `<div class="empty-state">Region statistics will appear here.</div>`;
  el.prototypeTable.innerHTML = `<div class="empty-state">Prototype tables will appear here.</div>`;
  updateGalleryInfo();
}

function setStatus(text) {
  el.statusText.textContent = text;
}

function setModelState(text) {
  el.modelStateText.textContent = text;
}

function setDetectorState(text) {
  el.detectorStateText.textContent = text;
}

function updateAlgorithmText() {
  const value = el.algorithmSelect.value;
  el.algorithmText.textContent = value === "som" ? "SOM" : value === "kmeans" ? "K-Means" : "Compare";
}

async function startCamera() {
  if (state.cameraRunning) {
    setStatus("Camera is already running.");
    return;
  }

  if (!window.isSecureContext) {
    setStatus(
      "Camera blocked: this page must run on HTTPS. GitHub Pages is OK, but make sure the URL starts with https://"
    );
    return;
  }

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus(
      "Camera API unavailable. Try Safari/Chrome directly, not an embedded preview or in-app browser."
    );
    return;
  }

  try {
    setStatus("Requesting camera permission...");

    let stream = null;
    let lastError = null;

    const cameraAttempts = [
      {
        name: "Back camera with ideal size",
        constraints: {
          video: {
            facingMode: { ideal: "environment" },
            width: { ideal: 640 },
            height: { ideal: 480 }
          },
          audio: false
        }
      },
      {
        name: "Front camera with ideal size",
        constraints: {
          video: {
            facingMode: { ideal: "user" },
            width: { ideal: 640 },
            height: { ideal: 480 }
          },
          audio: false
        }
      },
      {
        name: "Back camera simple",
        constraints: {
          video: {
            facingMode: "environment"
          },
          audio: false
        }
      },
      {
        name: "Front camera simple",
        constraints: {
          video: {
            facingMode: "user"
          },
          audio: false
        }
      },
      {
        name: "Any available camera",
        constraints: {
          video: true,
          audio: false
        }
      }
    ];

    for (const attempt of cameraAttempts) {
      try {
        setStatus(`Trying camera: ${attempt.name}...`);
        stream = await navigator.mediaDevices.getUserMedia(attempt.constraints);
        break;
      } catch (error) {
        lastError = error;
        console.warn(`Camera attempt failed: ${attempt.name}`, error);
      }
    }

    if (!stream) {
      throw lastError || new Error("No camera stream returned.");
    }

    state.stream = stream;

    el.video.setAttribute("autoplay", "");
    el.video.setAttribute("muted", "");
    el.video.setAttribute("playsinline", "");

    el.video.autoplay = true;
    el.video.muted = true;
    el.video.playsInline = true;
    el.video.srcObject = stream;

    await new Promise((resolve, reject) => {
      let resolved = false;

      const finish = () => {
        if (resolved) return;
        resolved = true;
        resolve();
      };

      el.video.onloadedmetadata = finish;
      el.video.oncanplay = finish;

      setTimeout(() => {
        if (el.video.videoWidth > 0 && el.video.videoHeight > 0) {
          finish();
        } else {
          reject(new Error("Video metadata did not load."));
        }
      }, 5000);
    });

    try {
      await el.video.play();
    } catch (playError) {
      console.warn("video.play() warning:", playError);

      if (!el.video.srcObject) {
        throw playError;
      }
    }

    state.cameraRunning = true;
    state.frameFrozen = false;
    state.frozenFrameImageData = null;

    setStatus("Camera started.");
    updateRuntimeSummary();

    setTimeout(() => {
      const frame = getCurrentFrameImageData();

      if (frame) {
        el.originalCtx.putImageData(frame, 0, 0);
      }
    }, 300);
  } catch (error) {
    console.error("Camera error:", error);

    const errorName = error && error.name ? error.name : "UnknownError";
    const errorMessage = error && error.message ? error.message : "";

    const messages = {
      NotAllowedError:
        "Camera permission denied. Open browser site settings and allow camera for this GitHub Pages site.",
      PermissionDeniedError:
        "Camera permission denied. Open browser site settings and allow camera.",
      NotFoundError:
        "No camera found on this device.",
      DevicesNotFoundError:
        "No camera found on this device.",
      NotReadableError:
        "Camera is busy or unavailable. Close other apps using the camera, then reload.",
      TrackStartError:
        "Camera could not start. Another app may be using it.",
      OverconstrainedError:
        "Camera constraints failed. The app tried several fallback settings but none worked.",
      ConstraintNotSatisfiedError:
        "Camera constraints failed on this device.",
      SecurityError:
        "Camera blocked by browser security. Use the direct HTTPS GitHub Pages URL.",
      AbortError:
        "Camera start was interrupted. Reload the page and try again.",
      TypeError:
        "Camera API unavailable. Use HTTPS and open the page directly in Safari or Chrome."
    };

    const friendlyMessage =
      messages[errorName] ||
      `Could not access camera: ${errorName}${errorMessage ? " - " + errorMessage : ""}`;

    setStatus(friendlyMessage);
  }
}

function stopCamera() {
  if (state.stream) {
    state.stream.getTracks().forEach((track) => track.stop());
  }

  state.stream = null;
  state.cameraRunning = false;
  state.segmentationRunning = false;
  state.frameFrozen = false;
  state.frozenFrameImageData = null;

  if (state.rafId) {
    cancelAnimationFrame(state.rafId);
    state.rafId = 0;
  }

  el.video.srcObject = null;
  el.toggleSegmentationBtn.textContent = "Start Live Segmentation";
  setStatus("Camera stopped.");
  updateRuntimeSummary();
}

function getCurrentFrameImageData() {
  if (state.frameFrozen && state.frozenFrameImageData) {
    return cloneImageData(state.frozenFrameImageData);
  }

  if (!state.cameraRunning || !el.video.videoWidth || !el.video.videoHeight) {
    return null;
  }

  const mirror = el.mirrorSelect.value === "on";
  const ctx = state.workCtx;

  ctx.save();
  ctx.clearRect(0, 0, WORK_WIDTH, WORK_HEIGHT);

  if (mirror) {
    ctx.translate(WORK_WIDTH, 0);
    ctx.scale(-1, 1);
  }

  ctx.drawImage(el.video, 0, 0, WORK_WIDTH, WORK_HEIGHT);
  ctx.restore();

  return ctx.getImageData(0, 0, WORK_WIDTH, WORK_HEIGHT);
}

function freezeFrame() {
  const frame = getCurrentFrameImageData();
  if (!frame) return;

  state.frameFrozen = true;
  state.frozenFrameImageData = cloneImageData(frame);
  el.originalCtx.putImageData(frame, 0, 0);
  setStatus("Frame frozen.");
}

function resumeLive() {
  state.frameFrozen = false;
  state.frozenFrameImageData = null;
  setStatus("Live resumed.");
}

async function loadDetector() {
  try {
    setDetectorState("Loading");
    setStatus("Loading detector...");
    state.detector = await cocoSsd.load();
    state.detectorLoaded = true;
    setDetectorState("Ready");
    setStatus("Detector loaded.");
    updateDetectionSummary();
  } catch (error) {
    console.error(error);
    setDetectorState("Failed");
    setStatus("Detector failed to load.");
  }
}

async function trainModelsFromFrames() {
  if (!state.cameraRunning && !state.frameFrozen) {
    setStatus("Start camera first.");
    return;
  }

  if (state.trainingInProgress) return;
  state.trainingInProgress = true;

  const trainFrames = clamp(Number(el.trainFramesInput.value) || 30, 1, 300);
  const samplesPerFrame = clamp(Number(el.samplesPerFrameInput.value) || 1200, 50, 20000);
  const featureMode = el.featureModeSelect.value;
  const iterations = clamp(Number(el.iterationsInput.value) || 3000, 100, 50000);

  const samples = [];
  setModelState("Collecting");
  setStatus("Collecting training frames...");

  for (let i = 0; i < trainFrames; i++) {
    const frame = getCurrentFrameImageData();
    if (!frame) {
      setStatus("Failed to capture training frames.");
      setModelState("Not trained");
      state.trainingInProgress = false;
      return;
    }

    el.originalCtx.putImageData(frame, 0, 0);
    collectRandomPixelSamples(frame, featureMode, samplesPerFrame, samples);

    if (!state.frameFrozen) {
      await sleep(25);
    }
  }

  setStatus("Training SOM...");
  const som = new SOM({
    rows: clamp(Number(el.somRowsInput.value) || 3, 1, 20),
    cols: clamp(Number(el.somColsInput.value) || 3, 1, 20),
    inputDim: samples[0].length,
    iterations,
    initialLearningRate: clamp(Number(el.learningRateInput.value) || 0.35, 0.001, 1),
    initialRadius: clamp(Number(el.radiusInput.value) || 1.8, 0.1, 100)
  });

  som.initialize(samples);
  await som.train(
    samples,
    async () => {
      drawErrorChart(som.history);
      await nextFrame();
    },
    Math.max(20, Math.floor(iterations / 50)),
    sampleArray(samples, Math.min(samples.length, 2000))
  );

  setStatus("Training K-Means...");
  const kmeans = trainKMeans(samples, clamp(Number(el.kmeansKInput.value) || 9, 2, 30), iterations);

  state.models.som = som;
  state.models.kmeans = kmeans;
  state.prevAssignments.som = null;
  state.prevAssignments.kmeans = null;

  redrawModelViews();
  updateModelSummary();
  setModelState("Ready");
  setStatus("Training complete.");
  state.trainingInProgress = false;
}

function toggleSegmentation() {
  if (!state.models.som || !state.models.kmeans) {
    setStatus("Train models first.");
    return;
  }

  state.segmentationRunning = !state.segmentationRunning;

  if (state.segmentationRunning) {
    el.toggleSegmentationBtn.textContent = "Stop Live Segmentation";
    state.lastFrameTime = performance.now();
    renderLoop();
    setStatus("Segmentation running.");
  } else {
    el.toggleSegmentationBtn.textContent = "Start Live Segmentation";
    if (state.rafId) cancelAnimationFrame(state.rafId);
    state.rafId = 0;
    setStatus("Segmentation stopped.");
  }
}

async function renderLoop(timestamp = performance.now()) {
  if (!state.segmentationRunning) return;

  try {
    const frame = getCurrentFrameImageData();
    if (!frame) {
      state.rafId = requestAnimationFrame(renderLoop);
      return;
    }

    el.originalCtx.putImageData(frame, 0, 0);

    clearCanvas(el.originalOverlayCtx, el.originalOverlayCanvas);
    if (state.detections && state.detections.length) {
      drawDetectionBoxes();
    }

    const result = runSegmentation(frame);
    el.segmentationCtx.putImageData(result.output, 0, 0);

    state.activeSegmentation.counts = result.counts;
    state.activeSegmentation.regions = result.regions;

    drawRegionBoxes(result.regions);

    if (state.detectorLoaded && el.objectDetectModeSelect.value !== "off" && state.frameCounter % DETECT_EVERY_N_FRAMES === 0) {
      await runDetection();
    }

    state.frameCounter++;
    maybeAdaptiveRetrain(frame);

    if (state.snapshotSequenceRunning) {
      const every = clamp(Number(el.snapshotEveryInput.value) || 30, 1, 10000);
      if (state.frameCounter % every === 0) {
        captureSnapshotCard();
      }
    }

    const delta = Math.max(1, timestamp - state.lastFrameTime);
    state.fps = 1000 / delta;
    state.lastFrameTime = timestamp;
    el.fpsText.textContent = state.fps.toFixed(1);

    updateRuntimeSummary();
    updateRegionSummary(result.regions);
    renderRegionTable(result.regions);

    state.rafId = requestAnimationFrame(renderLoop);
  } catch (error) {
    console.error(error);
    setStatus(`Render error: ${error.message}`);
    state.segmentationRunning = false;
    el.toggleSegmentationBtn.textContent = "Start Live Segmentation";
  }
}

function runSegmentation(frame) {
  const algorithm = el.algorithmSelect.value;
  const featureMode = el.featureModeSelect.value;
  const displayMode = el.displayModeSelect.value;
  const overlayAlpha = clamp(Number(el.overlayAlphaInput.value) || 72, 0, 100) / 100;
  const majorityFilter = el.majorityFilterSelect.value === "on";
  const temporalSmoothing = el.temporalSmoothSelect.value === "on";
  const temporalWeight = clamp(Number(el.temporalWeightInput.value) || 0.35, 0, 1);
  const blurSmoothing = el.smoothingSelect.value === "on";
  const minRegionSize = clamp(Number(el.regionMinSizeInput.value) || 600, 1, 100000);

  let assignments;
  let counts;
  let compareLeft = null;
  let compareRight = null;

  if (algorithm === "som" || algorithm === "compare") {
    const somRes = assignBySOM(frame, state.models.som, featureMode, state.prevAssignments.som, temporalSmoothing, temporalWeight);
    state.prevAssignments.som = somRes.assignments;
    compareLeft = renderByAssignments(frame, somRes.assignments, state.models.som.numNeurons, "som", state.models.som, displayMode, overlayAlpha);
    if (algorithm === "som") {
      assignments = somRes.assignments;
      counts = somRes.counts;
    }
  }

  if (algorithm === "kmeans" || algorithm === "compare") {
    const kmRes = assignByKMeans(frame, state.models.kmeans, featureMode, state.prevAssignments.kmeans, temporalSmoothing, temporalWeight);
    state.prevAssignments.kmeans = kmRes.assignments;
    compareRight = renderByAssignments(frame, kmRes.assignments, state.models.kmeans.k, "kmeans", state.models.kmeans, displayMode, overlayAlpha);
    if (algorithm === "kmeans") {
      assignments = kmRes.assignments;
      counts = kmRes.counts;
    }
  }

  if (algorithm === "compare") {
    const combined = new ImageData(WORK_WIDTH * 2, WORK_HEIGHT);

    for (let y = 0; y < WORK_HEIGHT; y++) {
      for (let x = 0; x < WORK_WIDTH; x++) {
        const src = (y * WORK_WIDTH + x) * 4;
        const left = (y * WORK_WIDTH * 2 + x) * 4;
        const right = (y * WORK_WIDTH * 2 + x + WORK_WIDTH) * 4;

        combined.data[left] = compareLeft.data[src];
        combined.data[left + 1] = compareLeft.data[src + 1];
        combined.data[left + 2] = compareLeft.data[src + 2];
        combined.data[left + 3] = 255;

        combined.data[right] = compareRight.data[src];
        combined.data[right + 1] = compareRight.data[src + 1];
        combined.data[right + 2] = compareRight.data[src + 2];
        combined.data[right + 3] = 255;
      }
    }

    el.compareCtx.putImageData(combined, 0, 0);

    assignments = state.prevAssignments.som;
    counts = countAssignments(assignments, state.models.som.numNeurons);
  }

  if (majorityFilter) {
    assignments = applyMajorityFilter(assignments, WORK_WIDTH, WORK_HEIGHT);
    counts = countAssignments(
      assignments,
      algorithm === "kmeans" ? state.models.kmeans.k : state.models.som.numNeurons
    );
  }

  const output = renderByAssignments(
    frame,
    assignments,
    algorithm === "kmeans" ? state.models.kmeans.k : state.models.som.numNeurons,
    algorithm === "kmeans" ? "kmeans" : "som",
    algorithm === "kmeans" ? state.models.kmeans : state.models.som,
    displayMode,
    overlayAlpha
  );

  if (blurSmoothing) {
    blurImageData(output, WORK_WIDTH, WORK_HEIGHT);
  }

  const regions = connectedComponents(assignments, WORK_WIDTH, WORK_HEIGHT, minRegionSize);
  return { output, counts, regions };
}

function assignBySOM(frame, model, featureMode, prevAssignments, temporalSmoothing, temporalWeight) {
  const assignments = new Uint16Array(WORK_WIDTH * WORK_HEIGHT);
  const counts = Array(model.numNeurons).fill(0);

  for (let y = 0; y < WORK_HEIGHT; y++) {
    for (let x = 0; x < WORK_WIDTH; x++) {
      const idx = y * WORK_WIDTH + x;
      const features = getPixelFeatures(frame, x, y, featureMode);

      let best = 0;
      let bestDist = Infinity;
      let prevDist = Infinity;

      for (let i = 0; i < model.numNeurons; i++) {
        const d = euclideanDistanceSq(features, model.weights[i]);
        if (d < bestDist) {
          bestDist = d;
          best = i;
        }
        if (prevAssignments && prevAssignments[idx] === i) prevDist = d;
      }

      let chosen = best;
      if (temporalSmoothing && prevAssignments) {
        const p = prevAssignments[idx];
        if (p < model.numNeurons && prevDist <= bestDist * (1 + temporalWeight * 1.5)) {
          chosen = p;
        }
      }

      assignments[idx] = chosen;
      counts[chosen]++;
    }
  }

  return { assignments, counts };
}

function assignByKMeans(frame, model, featureMode, prevAssignments, temporalSmoothing, temporalWeight) {
  const assignments = new Uint16Array(WORK_WIDTH * WORK_HEIGHT);
  const counts = Array(model.k).fill(0);

  for (let y = 0; y < WORK_HEIGHT; y++) {
    for (let x = 0; x < WORK_WIDTH; x++) {
      const idx = y * WORK_WIDTH + x;
      const features = getPixelFeatures(frame, x, y, featureMode);

      let best = 0;
      let bestDist = Infinity;
      let prevDist = Infinity;

      for (let i = 0; i < model.k; i++) {
        const d = euclideanDistanceSq(features, model.centroids[i]);
        if (d < bestDist) {
          bestDist = d;
          best = i;
        }
        if (prevAssignments && prevAssignments[idx] === i) prevDist = d;
      }

      let chosen = best;
      if (temporalSmoothing && prevAssignments) {
        const p = prevAssignments[idx];
        if (p < model.k && prevDist <= bestDist * (1 + temporalWeight * 1.5)) {
          chosen = p;
        }
      }

      assignments[idx] = chosen;
      counts[chosen]++;
    }
  }

  return { assignments, counts };
}

function renderByAssignments(frame, assignments, totalClusters, type, model, displayMode, overlayAlpha) {
  const out = new ImageData(WORK_WIDTH, WORK_HEIGHT);

  for (let y = 0; y < WORK_HEIGHT; y++) {
    for (let x = 0; x < WORK_WIDTH; x++) {
      const idx = y * WORK_WIDTH + x;
      const src = idx * 4;
      const cluster = assignments[idx];

      const clusterColor = getClusterColor(cluster, totalClusters);
      const proto = type === "som" ? model.weights[cluster] : model.centroids[cluster];
      const protoRGB = [
        clamp(Math.round(proto[0] * 255), 0, 255),
        clamp(Math.round(proto[1] * 255), 0, 255),
        clamp(Math.round(proto[2] * 255), 0, 255)
      ];

      let color;
      if (displayMode === "clusters") {
        color = clusterColor;
      } else if (displayMode === "prototypes") {
        color = protoRGB;
      } else {
        color = [
          Math.round((1 - overlayAlpha) * frame.data[src] + overlayAlpha * clusterColor[0]),
          Math.round((1 - overlayAlpha) * frame.data[src + 1] + overlayAlpha * clusterColor[1]),
          Math.round((1 - overlayAlpha) * frame.data[src + 2] + overlayAlpha * clusterColor[2])
        ];
      }

      out.data[src] = color[0];
      out.data[src + 1] = color[1];
      out.data[src + 2] = color[2];
      out.data[src + 3] = 255;
    }
  }

  return out;
}

function applyMajorityFilter(assignments, width, height) {
  const out = new Uint16Array(assignments.length);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const votes = new Map();

      for (let ky = -1; ky <= 1; ky++) {
        for (let kx = -1; kx <= 1; kx++) {
          const nx = x + kx;
          const ny = y + ky;
          if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;

          const id = assignments[ny * width + nx];
          votes.set(id, (votes.get(id) || 0) + 1);
        }
      }

      let bestId = assignments[y * width + x];
      let bestCount = -1;

      for (const [id, count] of votes.entries()) {
        if (count > bestCount) {
          bestId = id;
          bestCount = count;
        }
      }

      out[y * width + x] = bestId;
    }
  }

  return out;
}

function connectedComponents(assignments, width, height, minSize) {
  const visited = new Uint8Array(assignments.length);
  const regions = [];
  let regionId = 1;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      if (visited[idx]) continue;

      visited[idx] = 1;
      const cluster = assignments[idx];
      const queue = [idx];
      let q = 0;
      let area = 0;
      let xMin = x;
      let xMax = x;
      let yMin = y;
      let yMax = y;
      let xSum = 0;
      let ySum = 0;

      while (q < queue.length) {
        const cur = queue[q++];
        const cx = cur % width;
        const cy = Math.floor(cur / width);

        area++;
        xSum += cx;
        ySum += cy;
        xMin = Math.min(xMin, cx);
        xMax = Math.max(xMax, cx);
        yMin = Math.min(yMin, cy);
        yMax = Math.max(yMax, cy);

        const neighbors = [
          [cx - 1, cy],
          [cx + 1, cy],
          [cx, cy - 1],
          [cx, cy + 1]
        ];

        for (const [nx, ny] of neighbors) {
          if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
          const ni = ny * width + nx;
          if (visited[ni] || assignments[ni] !== cluster) continue;
          visited[ni] = 1;
          queue.push(ni);
        }
      }

      if (area >= minSize) {
        regions.push({
          id: regionId++,
          cluster,
          area,
          xMin,
          yMin,
          xMax,
          yMax,
          width: xMax - xMin + 1,
          height: yMax - yMin + 1,
          cx: xSum / area,
          cy: ySum / area
        });
      }
    }
  }

  regions.sort((a, b) => b.area - a.area);
  return regions;
}

function blurImageData(imageData, width, height) {
  const src = new Uint8ClampedArray(imageData.data);
  const dst = imageData.data;

  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      let sr = 0;
      let sg = 0;
      let sb = 0;

      for (let ky = -1; ky <= 1; ky++) {
        for (let kx = -1; kx <= 1; kx++) {
          const idx = ((y + ky) * width + (x + kx)) * 4;
          sr += src[idx];
          sg += src[idx + 1];
          sb += src[idx + 2];
        }
      }

      const out = (y * width + x) * 4;
      dst[out] = Math.round(sr / 9);
      dst[out + 1] = Math.round(sg / 9);
      dst[out + 2] = Math.round(sb / 9);
      dst[out + 3] = 255;
    }
  }
}

async function runDetection() {
  if (!state.detectorLoaded) return;

  const mode = el.objectDetectModeSelect.value;
  if (mode === "off") {
    state.detections = [];
    clearCanvas(el.originalOverlayCtx, el.originalOverlayCanvas);
    updateDetectionSummary();
    return;
  }

  const threshold = clamp(Number(el.objectScoreInput.value) || 0.6, 0.1, 1);
  const predictions = await state.detector.detect(el.video);

  state.detections = predictions.filter((p) => {
    if (p.score < threshold) return false;
    if (mode === "person") return p.class === "person";
    return true;
  });

  clearCanvas(el.originalOverlayCtx, el.originalOverlayCanvas);
  drawDetectionBoxes();
  updateDetectionSummary();
}

function drawDetectionBoxes() {
  const ctx = el.originalOverlayCtx;
  const sx = WORK_WIDTH / Math.max(1, el.video.videoWidth || WORK_WIDTH);
  const sy = WORK_HEIGHT / Math.max(1, el.video.videoHeight || WORK_HEIGHT);
  const mirrored = el.mirrorSelect.value === "on";

  ctx.save();
  ctx.lineWidth = 2;
  ctx.font = "12px Arial";
  ctx.textBaseline = "top";

  for (const det of state.detections) {
    let [x, y, w, h] = det.bbox;
    x *= sx;
    y *= sy;
    w *= sx;
    h *= sy;

    if (mirrored) {
      x = WORK_WIDTH - x - w;
    }

    ctx.strokeStyle = PERSON_COLOR;
    ctx.fillStyle = PERSON_COLOR;
    ctx.strokeRect(x, y, w, h);

    const label = `${det.class} ${(det.score * 100).toFixed(0)}%`;
    const tw = ctx.measureText(label).width + 10;
    ctx.fillRect(x, Math.max(0, y - 18), tw, 16);
    ctx.fillStyle = "#08111f";
    ctx.fillText(label, x + 5, Math.max(0, y - 16));
    ctx.fillStyle = PERSON_COLOR;
  }

  ctx.restore();
}

function drawRegionBoxes(regions) {
  clearCanvas(el.segmentationOverlayCtx, el.segmentationOverlayCanvas);
  if (el.drawRegionBoxesSelect.value !== "on") return;
  if (!regions || !regions.length) return;

  const ctx = el.segmentationOverlayCtx;
  const visibleRegions = regions
    .slice()
    .sort((a, b) => b.area - a.area)
    .slice(0, 8);

  ctx.save();
  ctx.lineWidth = 2;
  ctx.font = "12px Arial";
  ctx.textBaseline = "top";

  for (const r of visibleRegions) {
    ctx.strokeStyle = REGION_COLOR;
    ctx.fillStyle = REGION_COLOR;
    ctx.strokeRect(r.xMin, r.yMin, r.width, r.height);

    const label = `R${r.id} C${r.cluster + 1} A=${r.area}`;
    const tw = ctx.measureText(label).width + 10;
    const y = Math.max(0, r.yMin - 18);

    ctx.fillRect(r.xMin, y, tw, 16);
    ctx.fillStyle = "#08111f";
    ctx.fillText(label, r.xMin + 5, y + 1);
    ctx.fillStyle = REGION_COLOR;
  }

  ctx.restore();
}

function maybeAdaptiveRetrain(frame) {
  if (el.adaptiveRetrainSelect.value !== "on") return;
  if (!state.models.som || !state.models.kmeans || state.frameFrozen) return;

  state.adaptiveFrameCounter++;
  const every = clamp(Number(el.adaptiveRateInput.value) || 18, 1, 500);
  if (state.adaptiveFrameCounter % every !== 0) return;

  const samples = [];
  collectRandomPixelSamples(
    frame,
    el.featureModeSelect.value,
    Math.max(60, Math.floor((Number(el.samplesPerFrameInput.value) || 1200) * 0.08)),
    samples
  );

  state.models.som.onlineAdapt(samples, { learningRate: 0.03, radius: 0.8 });
  kmeansOnlineAdapt(state.models.kmeans, samples, 0.03);
  redrawModelViews();
  updateModelSummary();
}

function kmeansOnlineAdapt(model, samples, lr) {
  for (const sample of samples) {
    let best = 0;
    let bestDist = Infinity;
    for (let i = 0; i < model.k; i++) {
      const d = euclideanDistanceSq(sample, model.centroids[i]);
      if (d < bestDist) {
        bestDist = d;
        best = i;
      }
    }
    for (let d = 0; d < model.dim; d++) {
      model.centroids[best][d] += lr * (sample[d] - model.centroids[best][d]);
    }
  }
}

function redrawModelViews() {
  drawSomMap();
  drawKMeansMap();
  drawUMatrix();
  renderPrototypeTable();
}

function drawSomMap() {
  clearCanvas(el.somMapCtx, el.somMapCanvas);
  const model = state.models.som;
  if (!model) return;

  const ctx = el.somMapCtx;
  const padding = 18;
  const cw = (el.somMapCanvas.width - padding * 2) / model.cols;
  const ch = (el.somMapCanvas.height - padding * 2) / model.rows;

  for (let r = 0; r < model.rows; r++) {
    for (let c = 0; c < model.cols; c++) {
      const i = r * model.cols + c;
      const [rr, gg, bb] = model.getPrototypeRGB(i);
      const x = padding + c * cw;
      const y = padding + r * ch;

      ctx.fillStyle = `rgb(${rr},${gg},${bb})`;
      ctx.fillRect(x, y, cw, ch);
      ctx.strokeStyle = "rgba(255,255,255,0.2)";
      ctx.strokeRect(x, y, cw, ch);

      ctx.fillStyle = getPerceivedLuminance(rr, gg, bb) > 0.55 ? "#111827" : "#f8fafc";
      ctx.font = "bold 12px Arial";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(`C${i + 1}`, x + cw / 2, y + ch / 2);
    }
  }
}

function drawKMeansMap() {
  clearCanvas(el.kmeansCtx, el.kmeansCanvas);
  const model = state.models.kmeans;
  if (!model) return;

  const cols = Math.ceil(Math.sqrt(model.k));
  const rows = Math.ceil(model.k / cols);
  const ctx = el.kmeansCtx;
  const padding = 18;
  const cw = (el.kmeansCanvas.width - padding * 2) / cols;
  const ch = (el.kmeansCanvas.height - padding * 2) / rows;

  for (let i = 0; i < model.k; i++) {
    const c = i % cols;
    const r = Math.floor(i / cols);
    const x = padding + c * cw;
    const y = padding + r * ch;

    const centroid = model.centroids[i];
    const rr = clamp(Math.round(centroid[0] * 255), 0, 255);
    const gg = clamp(Math.round(centroid[1] * 255), 0, 255);
    const bb = clamp(Math.round(centroid[2] * 255), 0, 255);

    ctx.fillStyle = `rgb(${rr},${gg},${bb})`;
    ctx.fillRect(x, y, cw, ch);
    ctx.strokeStyle = "rgba(255,255,255,0.2)";
    ctx.strokeRect(x, y, cw, ch);

    ctx.fillStyle = getPerceivedLuminance(rr, gg, bb) > 0.55 ? "#111827" : "#f8fafc";
    ctx.font = "bold 12px Arial";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(`K${i + 1}`, x + cw / 2, y + ch / 2);
  }
}

function drawUMatrix() {
  clearCanvas(el.uMatrixCtx, el.uMatrixCanvas);
  const model = state.models.som;
  if (!model) return;

  const values = model.computeUMatrix();
  const padding = 18;
  const cw = (el.uMatrixCanvas.width - padding * 2) / model.cols;
  const ch = (el.uMatrixCanvas.height - padding * 2) / model.rows;
  const ctx = el.uMatrixCtx;

  for (let r = 0; r < model.rows; r++) {
    for (let c = 0; c < model.cols; c++) {
      const i = r * model.cols + c;
      const x = padding + c * cw;
      const y = padding + r * ch;
      const shade = Math.round(values[i] * 255);

      ctx.fillStyle = `rgb(${shade},${shade},${shade})`;
      ctx.fillRect(x, y, cw, ch);
      ctx.strokeStyle = "rgba(255,255,255,0.2)";
      ctx.strokeRect(x, y, cw, ch);
    }
  }
}

function drawErrorChart(history) {
  clearCanvas(el.errorChartCtx, el.errorChartCanvas);
  if (!history.length) return;

  const ctx = el.errorChartCtx;
  const padding = 40;
  const w = el.errorChartCanvas.width - padding * 2;
  const h = el.errorChartCanvas.height - padding * 2;
  const xs = history.map((p) => p.iteration);
  const ys = history.map((p) => p.error);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const xr = maxX - minX || 1;
  const yr = maxY - minY || 1;

  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 2;
  ctx.beginPath();

  history.forEach((p, i) => {
    const x = padding + ((p.iteration - minX) / xr) * w;
    const y = padding + h - ((p.error - minY) / yr) * h;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });

  ctx.stroke();
}

function updateRuntimeSummary() {
  el.runtimeSummary.innerHTML = `
    <div class="kv">
      <div>Camera</div><div><span class="badge">${state.cameraRunning ? "Running" : "Stopped"}</span></div>
      <div>Segmentation</div><div><span class="badge">${state.segmentationRunning ? "Live" : "Off"}</span></div>
      <div>Frame source</div><div><span class="badge">${state.frameFrozen ? "Frozen" : "Live"}</span></div>
      <div>FPS</div><div><span class="badge">${state.fps.toFixed(1)}</span></div>
    </div>
  `;
}

function updateModelSummary() {
  if (!state.models.som || !state.models.kmeans) {
    el.modelSummary.innerHTML = `<div class="empty-state">No trained models.</div>`;
    return;
  }

  el.modelSummary.innerHTML = `
    <div class="kv">
      <div>SOM</div><div><span class="badge">${state.models.som.rows}×${state.models.som.cols}</span></div>
      <div>SOM QE</div><div><span class="badge">${state.models.som.finalQuantizationError?.toFixed(4) ?? "-"}</span></div>
      <div>K-Means K</div><div><span class="badge">${state.models.kmeans.k}</span></div>
      <div>K-Means inertia</div><div><span class="badge">${state.models.kmeans.inertia.toFixed(2)}</span></div>
    </div>
  `;
}

function updateDetectionSummary() {
  const detections = state.detections || [];
  const people = detections.filter((d) => d.class === "person").length;

  el.detectionSummary.innerHTML = `
    <div class="kv">
      <div>Detector</div><div><span class="badge">${state.detectorLoaded ? "Ready" : "Off"}</span></div>
      <div>Objects shown</div><div><span class="badge">${detections.length}</span></div>
      <div>People shown</div><div><span class="badge">${people}</span></div>
    </div>
  `;
}

function updateRegionSummary(regions) {
  if (!regions.length) {
    el.regionSummary.innerHTML = `<div class="empty-state">No segmentation regions yet.</div>`;
    return;
  }

  const largest = regions.reduce((a, b) => (a.area > b.area ? a : b));
  el.regionSummary.innerHTML = `
    <div class="kv">
      <div>Regions</div><div><span class="badge">${regions.length}</span></div>
      <div>Largest region</div><div><span class="badge">R${largest.id}</span></div>
      <div>Area</div><div><span class="badge">${largest.area}</span></div>
    </div>
  `;
}

function renderRegionTable(regions) {
  if (!regions.length) {
    el.regionTable.innerHTML = `<div class="empty-state">Region statistics will appear here.</div>`;
    return;
  }

  let html = `<table class="data-table"><thead><tr>
    <th>Region</th><th>Cluster</th><th>Area</th><th>Box</th><th>Centroid</th>
  </tr></thead><tbody>`;

  for (const r of regions) {
    html += `<tr>
      <td>R${r.id}</td>
      <td>C${r.cluster + 1}</td>
      <td>${r.area}</td>
      <td>${r.width}×${r.height}</td>
      <td>(${r.cx.toFixed(1)}, ${r.cy.toFixed(1)})</td>
    </tr>`;
  }

  html += `</tbody></table>`;
  el.regionTable.innerHTML = html;
}

function renderPrototypeTable() {
  if (!state.models.som || !state.models.kmeans) {
    el.prototypeTable.innerHTML = `<div class="empty-state">Prototype tables will appear here.</div>`;
    return;
  }

  const hasHSV = el.featureModeSelect.value === "rgbhsv";
  let html = `<table class="data-table"><thead><tr>
    <th>Type</th><th>ID</th><th>R</th><th>G</th><th>B</th>${hasHSV ? "<th>H</th><th>S</th><th>V</th>" : ""}
  </tr></thead><tbody>`;

  for (let i = 0; i < state.models.som.numNeurons; i++) {
    const w = state.models.som.weights[i];
    html += `<tr>
      <td>SOM</td>
      <td>C${i + 1}</td>
      <td>${Math.round(w[0] * 255)}</td>
      <td>${Math.round(w[1] * 255)}</td>
      <td>${Math.round(w[2] * 255)}</td>
      ${hasHSV ? `<td>${(w[3] * 360).toFixed(1)}</td><td>${w[4].toFixed(3)}</td><td>${w[5].toFixed(3)}</td>` : ""}
    </tr>`;
  }

  for (let i = 0; i < state.models.kmeans.k; i++) {
    const c = state.models.kmeans.centroids[i];
    html += `<tr>
      <td>KMeans</td>
      <td>K${i + 1}</td>
      <td>${Math.round(c[0] * 255)}</td>
      <td>${Math.round(c[1] * 255)}</td>
      <td>${Math.round(c[2] * 255)}</td>
      ${hasHSV ? `<td>${(c[3] * 360).toFixed(1)}</td><td>${c[4].toFixed(3)}</td><td>${c[5].toFixed(3)}</td>` : ""}
    </tr>`;
  }

  html += `</tbody></table>`;
  el.prototypeTable.innerHTML = html;
}

function saveModelJson() {
  if (!state.models.som || !state.models.kmeans) {
    setStatus("Train models first.");
    return;
  }

  const payload = {
    featureMode: el.featureModeSelect.value,
    som: {
      rows: state.models.som.rows,
      cols: state.models.som.cols,
      inputDim: state.models.som.inputDim,
      iterations: state.models.som.iterations,
      initialLearningRate: state.models.som.initialLearningRate,
      initialRadius: state.models.som.initialRadius,
      weights: state.models.som.weights,
      finalQuantizationError: state.models.som.finalQuantizationError,
      history: state.models.som.history
    },
    kmeans: state.models.kmeans
  };

  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "vision-models.json";
  a.click();
}

async function loadModelJson(event) {
  const file = event.target.files?.[0];
  if (!file) return;

  try {
    const data = JSON.parse(await file.text());
    const som = new SOM({
      rows: data.som.rows,
      cols: data.som.cols,
      inputDim: data.som.inputDim,
      iterations: data.som.iterations,
      initialLearningRate: data.som.initialLearningRate,
      initialRadius: data.som.initialRadius
    });
    som.weights = data.som.weights;
    som.finalQuantizationError = data.som.finalQuantizationError;
    som.history = data.som.history || [];

    state.models.som = som;
    state.models.kmeans = data.kmeans;

    redrawModelViews();
    updateModelSummary();
    setModelState("Loaded");
    setStatus("Model JSON loaded.");
  } catch (error) {
    console.error(error);
    setStatus("Failed to load model.");
  }

  event.target.value = "";
}

function captureSnapshotCard() {
  const card = document.createElement("div");
  card.className = "snapshot-card";

  const img = new Image();
  img.src = el.segmentationCanvas.toDataURL("image/png");

  const meta = document.createElement("div");
  meta.className = "snapshot-meta";
  meta.innerHTML = `<small>Snapshot #${++state.snapshotIndex} • ${new Date().toLocaleTimeString()}</small>`;

  const btn = document.createElement("button");
  btn.type = "button";
  btn.textContent = "Download";
  btn.onclick = () => {
    const a = document.createElement("a");
    a.href = img.src;
    a.download = `snapshot-${state.snapshotIndex}.png`;
    a.click();
  };

  meta.appendChild(btn);
  card.appendChild(img);
  card.appendChild(meta);
  el.snapshotGallery.prepend(card);
  updateGalleryInfo();
}

function clearGallery() {
  el.snapshotGallery.innerHTML = "";
  state.snapshotIndex = 0;
  updateGalleryInfo();
}

function updateGalleryInfo() {
  el.galleryInfo.textContent =
    `${el.snapshotGallery.children.length} snapshots captured${state.snapshotSequenceRunning ? " • sequence running" : ""}`;
}

function collectRandomPixelSamples(imageData, featureMode, count, out) {
  const total = imageData.width * imageData.height;
  for (let i = 0; i < count; i++) {
    const idx = Math.floor(Math.random() * total);
    const x = idx % imageData.width;
    const y = Math.floor(idx / imageData.width);
    out.push(getPixelFeatures(imageData, x, y, featureMode));
  }
}

function getPixelFeatures(imageData, x, y, featureMode) {
  const idx = (y * imageData.width + x) * 4;
  const d = imageData.data;
  const r = d[idx] / 255;
  const g = d[idx + 1] / 255;
  const b = d[idx + 2] / 255;

  if (featureMode === "rgb") return [r, g, b];
  const hsv = rgbToHsvNormalized(r, g, b);
  return [r, g, b, hsv.h, hsv.s, hsv.v];
}

function rgbToHsvNormalized(r, g, b) {
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const delta = max - min;
  let h = 0;
  const s = max === 0 ? 0 : delta / max;
  const v = max;

  if (delta !== 0) {
    if (max === r) h = ((g - b) / delta) % 6;
    else if (max === g) h = (b - r) / delta + 2;
    else h = (r - g) / delta + 4;
    h /= 6;
    if (h < 0) h += 1;
  }

  return { h, s, v };
}

function trainKMeans(samples, k, iterations) {
  const dim = samples[0].length;
  let centroids = Array.from({ length: k }, () => samples[Math.floor(Math.random() * samples.length)].slice());
  let assignments = new Int32Array(samples.length).fill(-1);
  const maxIter = Math.min(iterations, 100);

  for (let t = 0; t < maxIter; t++) {
    let changed = false;

    for (let i = 0; i < samples.length; i++) {
      let best = 0;
      let bestDist = Infinity;
      for (let c = 0; c < k; c++) {
        const d = euclideanDistanceSq(samples[i], centroids[c]);
        if (d < bestDist) {
          bestDist = d;
          best = c;
        }
      }
      if (assignments[i] !== best) {
        assignments[i] = best;
        changed = true;
      }
    }

    const sums = Array.from({ length: k }, () => Array(dim).fill(0));
    const counts = Array(k).fill(0);

    for (let i = 0; i < samples.length; i++) {
      const c = assignments[i];
      counts[c]++;
      for (let d = 0; d < dim; d++) sums[c][d] += samples[i][d];
    }

    for (let c = 0; c < k; c++) {
      if (counts[c] === 0) {
        centroids[c] = samples[Math.floor(Math.random() * samples.length)].slice();
      } else {
        for (let d = 0; d < dim; d++) {
          centroids[c][d] = sums[c][d] / counts[c];
        }
      }
    }

    if (!changed) break;
  }

  let inertia = 0;
  const counts = Array(k).fill(0);
  for (let i = 0; i < samples.length; i++) {
    let best = 0;
    let bestDist = Infinity;
    for (let c = 0; c < k; c++) {
      const d = euclideanDistanceSq(samples[i], centroids[c]);
      if (d < bestDist) {
        bestDist = d;
        best = c;
      }
    }
    counts[best]++;
    inertia += bestDist;
  }

  return { type: "kmeans", k, dim, centroids, counts, inertia };
}

function countAssignments(assignments, k) {
  const counts = Array(k).fill(0);
  for (let i = 0; i < assignments.length; i++) counts[assignments[i]]++;
  return counts;
}

function euclideanDistanceSq(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return s;
}

function clearCanvas(ctx, canvas) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

function cloneImageData(imageData) {
  return new ImageData(new Uint8ClampedArray(imageData.data), imageData.width, imageData.height);
}

function getClusterColor(index, total) {
  const hue = total <= 1 ? 0 : (index / total) * 360;
  return hslToRgb(hue / 360, 0.78, 0.54);
}

function hslToRgb(h, s, l) {
  if (s === 0) {
    const v = Math.round(l * 255);
    return [v, v, v];
  }

  const hue2rgb = (p, q, t) => {
    if (t < 0) t += 1;
    if (t > 1) t -= 1;
    if (t < 1 / 6) return p + (q - p) * 6 * t;
    if (t < 1 / 2) return q;
    if (t < 2 / 3) return p + (q - p) * (2 / 3 - t) * 6;
    return p;
  };

  const q = l < 0.5 ? l * (1 + s) : l + s - l * s;
  const p = 2 * l - q;

  return [
    Math.round(hue2rgb(p, q, h + 1 / 3) * 255),
    Math.round(hue2rgb(p, q, h) * 255),
    Math.round(hue2rgb(p, q, h - 1 / 3) * 255)
  ];
}

function getPerceivedLuminance(r, g, b) {
  return (0.299 * r + 0.587 * g + 0.114 * b) / 255;
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function nextFrame() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

function sampleArray(arr, n) {
  if (arr.length <= n) return arr.slice();
  const out = new Array(n);
  for (let i = 0; i < n; i++) out[i] = arr[Math.floor(Math.random() * arr.length)];
  return out;
}

class SOM {
  constructor({ rows, cols, inputDim, iterations, initialLearningRate, initialRadius }) {
    this.rows = rows;
    this.cols = cols;
    this.inputDim = inputDim;
    this.iterations = iterations;
    this.initialLearningRate = initialLearningRate;
    this.initialRadius = initialRadius;
    this.numNeurons = rows * cols;
    this.weights = Array.from({ length: this.numNeurons }, () => Array(inputDim).fill(0));
    this.history = [];
    this.finalQuantizationError = null;
  }

  initialize(samples) {
    for (let i = 0; i < this.numNeurons; i++) {
      this.weights[i] = samples[Math.floor(Math.random() * samples.length)].slice();
    }
  }

  async train(samples, onProgress, reportEvery, qeProbe) {
    for (let iter = 1; iter <= this.iterations; iter++) {
      const x = samples[Math.floor(Math.random() * samples.length)];
      const learningRate = this.decayLearningRate(iter);
      const radius = this.decayRadius(iter);
      const bmu = this.findBMU(x);

      for (let i = 0; i < this.numNeurons; i++) {
        const distSq = this.gridDistanceSq(i, bmu.index);
        const radiusSq = radius * radius;
        const influence = radiusSq > 1e-9
          ? Math.exp(-distSq / (2 * radiusSq))
          : (i === bmu.index ? 1 : 0);

        if (influence < 1e-6) continue;

        for (let d = 0; d < this.inputDim; d++) {
          this.weights[i][d] += learningRate * influence * (x[d] - this.weights[i][d]);
        }
      }

      if (iter % reportEvery === 0 || iter === this.iterations) {
        const error = this.quantizationError(qeProbe);
        this.history.push({ iteration: iter, error });
        if (onProgress) {
          await onProgress({ iteration: iter, learningRate, radius, quantizationError: error });
        }
      }
    }

    this.finalQuantizationError = this.quantizationError(qeProbe);
  }

  onlineAdapt(samples, { learningRate = 0.03, radius = 0.8 } = {}) {
    for (const x of samples) {
      const bmu = this.findBMU(x);

      for (let i = 0; i < this.numNeurons; i++) {
        const distSq = this.gridDistanceSq(i, bmu.index);
        const radiusSq = radius * radius;
        const influence = radiusSq > 1e-9
          ? Math.exp(-distSq / (2 * radiusSq))
          : (i === bmu.index ? 1 : 0);

        if (influence < 1e-6) continue;

        for (let d = 0; d < this.inputDim; d++) {
          this.weights[i][d] += learningRate * influence * (x[d] - this.weights[i][d]);
        }
      }
    }
  }

  decayLearningRate(iteration) {
    return Math.max(0.01, this.initialLearningRate * Math.exp(-3 * (iteration / this.iterations)));
  }

  decayRadius(iteration) {
    return Math.max(0.35, this.initialRadius * Math.exp(-3 * (iteration / this.iterations)));
  }

  findBMU(vector) {
    let bestIndex = 0;
    let bestDist = Infinity;

    for (let i = 0; i < this.numNeurons; i++) {
      const d = euclideanDistanceSq(vector, this.weights[i]);
      if (d < bestDist) {
        bestDist = d;
        bestIndex = i;
      }
    }

    return { index: bestIndex, distanceSq: bestDist };
  }

  quantizationError(samples) {
    let total = 0;
    for (const s of samples) total += Math.sqrt(this.findBMU(s).distanceSq);
    return total / samples.length;
  }

  gridDistanceSq(a, b) {
    const ra = Math.floor(a / this.cols);
    const ca = a % this.cols;
    const rb = Math.floor(b / this.cols);
    const cb = b % this.cols;
    return (ra - rb) ** 2 + (ca - cb) ** 2;
  }

  getPrototypeRGB(index) {
    const w = this.weights[index];
    return [
      clamp(Math.round(w[0] * 255), 0, 255),
      clamp(Math.round(w[1] * 255), 0, 255),
      clamp(Math.round(w[2] * 255), 0, 255)
    ];
  }

  getNeighborIndexes(index) {
    const r = Math.floor(index / this.cols);
    const c = index % this.cols;
    const out = [];

    [[r - 1, c], [r + 1, c], [r, c - 1], [r, c + 1]].forEach(([rr, cc]) => {
      if (rr >= 0 && rr < this.rows && cc >= 0 && cc < this.cols) {
        out.push(rr * this.cols + cc);
      }
    });

    return out;
  }

  computeUMatrix() {
    const values = new Array(this.numNeurons).fill(0);

    for (let i = 0; i < this.numNeurons; i++) {
      const n = this.getNeighborIndexes(i);
      if (!n.length) continue;

      let s = 0;
      for (const j of n) s += Math.sqrt(euclideanDistanceSq(this.weights[i], this.weights[j]));
      values[i] = s / n.length;
    }

    const min = Math.min(...values);
    const max = Math.max(...values);
    const range = max - min || 1;
    return values.map((v) => (v - min) / range);
  }
}
