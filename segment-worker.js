self.onmessage = (event) => {
  const msg = event.data;
  if (msg.type !== "segment") return;

  const width = msg.width;
  const height = msg.height;
  const pixels = new Uint8ClampedArray(msg.pixels);
  const image = { width, height, data: pixels };

  const featureMode = msg.featureMode;
  const algorithm = msg.algorithm;
  const displayMode = msg.displayMode;
  const overlayAlpha = msg.overlayAlpha;
  const blurSmoothing = !!msg.blurSmoothing;
  const majorityFilter = !!msg.majorityFilter;
  const temporalSmoothing = !!msg.temporalSmoothing;
  const temporalWeight = msg.temporalWeight ?? 0.35;
  const regionMinSize = msg.regionMinSize ?? 80;

  const somModel = msg.models.som;
  const kmeansModel = msg.models.kmeans;

  const prevSom = msg.prevAssignments?.som ? new Uint16Array(msg.prevAssignments.som) : null;
  const prevKmeans = msg.prevAssignments?.kmeans ? new Uint16Array(msg.prevAssignments.kmeans) : null;

  const somResult = somModel ? runSOMSegmentation(image, somModel, featureMode, prevSom, temporalSmoothing, temporalWeight) : null;
  const kmeansResult = kmeansModel ? runKMeansSegmentation(image, kmeansModel, featureMode, prevKmeans, temporalSmoothing, temporalWeight) : null;

  if (somResult && majorityFilter) {
    somResult.assignments = applyMajorityFilter(somResult.assignments, width, height);
    somResult.counts = countAssignments(somResult.assignments, somModel.rows * somModel.cols);
  }
  if (kmeansResult && majorityFilter) {
    kmeansResult.assignments = applyMajorityFilter(kmeansResult.assignments, width, height);
    kmeansResult.counts = countAssignments(kmeansResult.assignments, kmeansModel.k);
  }

  const active = algorithm === "kmeans" ? "kmeans" : "som";
  const activeAssignments = active === "som" ? somResult?.assignments : kmeansResult?.assignments;
  const activeClusterCount = active === "som" ? (somModel ? somModel.rows * somModel.cols : 0) : (kmeansModel ? kmeansModel.k : 0);

  const activeRegions = activeAssignments
    ? connectedComponents(activeAssignments, width, height, regionMinSize)
    : [];

  let segmentationPixels;
  if (algorithm === "kmeans") {
    segmentationPixels = renderSegmentation(image, kmeansResult.assignments, {
      totalClusters: kmeansModel.k,
      modelType: "kmeans",
      model: kmeansModel,
      displayMode,
      overlayAlpha
    });
  } else {
    segmentationPixels = renderSegmentation(image, somResult.assignments, {
      totalClusters: somModel.rows * somModel.cols,
      modelType: "som",
      model: somModel,
      displayMode,
      overlayAlpha
    });
  }

  if (blurSmoothing) {
    blurRGB(segmentationPixels, width, height);
  }

  let comparePixels = null;
  let compareWidth = 0;
  let compareHeight = 0;

  if (algorithm === "compare" && somResult && kmeansResult) {
    const left = renderSegmentation(image, somResult.assignments, {
      totalClusters: somModel.rows * somModel.cols,
      modelType: "som",
      model: somModel,
      displayMode,
      overlayAlpha
    });

    const right = renderSegmentation(image, kmeansResult.assignments, {
      totalClusters: kmeansModel.k,
      modelType: "kmeans",
      model: kmeansModel,
      displayMode,
      overlayAlpha
    });

    compareWidth = width * 2;
    compareHeight = height;
    comparePixels = new Uint8ClampedArray(compareWidth * compareHeight * 4);

    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const srcIdx = (y * width + x) * 4;
        const leftIdx = (y * compareWidth + x) * 4;
        const rightIdx = (y * compareWidth + (x + width)) * 4;

        comparePixels[leftIdx] = left[srcIdx];
        comparePixels[leftIdx + 1] = left[srcIdx + 1];
        comparePixels[leftIdx + 2] = left[srcIdx + 2];
        comparePixels[leftIdx + 3] = 255;

        comparePixels[rightIdx] = right[srcIdx];
        comparePixels[rightIdx + 1] = right[srcIdx + 1];
        comparePixels[rightIdx + 2] = right[srcIdx + 2];
        comparePixels[rightIdx + 3] = 255;
      }
    }

    drawVerticalDivider(comparePixels, compareWidth, compareHeight, width);
  }

  self.postMessage({
    type: "segmentResult",
    segWidth: width,
    segHeight: height,
    segmentationPixels: segmentationPixels.buffer,
    comparePixels: comparePixels ? comparePixels.buffer : null,
    compareWidth,
    compareHeight,
    activeCounts: active === "som" ? somResult?.counts || [] : kmeansResult?.counts || [],
    somCounts: somResult?.counts || [],
    kmeansCounts: kmeansResult?.counts || [],
    activeRegions,
    nextPrevSom: somResult ? somResult.assignments.buffer : null,
    nextPrevKmeans: kmeansResult ? kmeansResult.assignments.buffer : null
  }, [
    segmentationPixels.buffer,
    ...(comparePixels ? [comparePixels.buffer] : []),
    ...(somResult ? [somResult.assignments.buffer] : []),
    ...(kmeansResult ? [kmeansResult.assignments.buffer] : [])
  ]);
};

function runSOMSegmentation(image, model, featureMode, prevAssignments, temporalSmoothing, temporalWeight) {
  const totalClusters = model.rows * model.cols;
  const assignments = new Uint16Array(image.width * image.height);
  const counts = Array(totalClusters).fill(0);

  for (let y = 0; y < image.height; y++) {
    for (let x = 0; x < image.width; x++) {
      const idx = y * image.width + x;
      const features = getPixelFeatures(image, x, y, featureMode);

      let best = 0;
      let bestDist = Infinity;
      let prevDist = Infinity;

      for (let i = 0; i < totalClusters; i++) {
        const d = euclideanDistanceSq(features, model.weights[i]);
        if (d < bestDist) {
          bestDist = d;
          best = i;
        }
        if (prevAssignments && prevAssignments[idx] === i) {
          prevDist = d;
        }
      }

      let finalCluster = best;
      if (temporalSmoothing && prevAssignments && prevAssignments[idx] !== undefined) {
        const p = prevAssignments[idx];
        if (p < totalClusters && p !== best && prevDist <= bestDist * (1 + temporalWeight * 1.5)) {
          finalCluster = p;
        }
      }

      assignments[idx] = finalCluster;
      counts[finalCluster]++;
    }
  }

  return { assignments, counts };
}

function runKMeansSegmentation(image, model, featureMode, prevAssignments, temporalSmoothing, temporalWeight) {
  const assignments = new Uint16Array(image.width * image.height);
  const counts = Array(model.k).fill(0);

  for (let y = 0; y < image.height; y++) {
    for (let x = 0; x < image.width; x++) {
      const idx = y * image.width + x;
      const features = getPixelFeatures(image, x, y, featureMode);

      let best = 0;
      let bestDist = Infinity;
      let prevDist = Infinity;

      for (let i = 0; i < model.k; i++) {
        const d = euclideanDistanceSq(features, model.centroids[i]);
        if (d < bestDist) {
          bestDist = d;
          best = i;
        }
        if (prevAssignments && prevAssignments[idx] === i) {
          prevDist = d;
        }
      }

      let finalCluster = best;
      if (temporalSmoothing && prevAssignments && prevAssignments[idx] !== undefined) {
        const p = prevAssignments[idx];
        if (p < model.k && p !== best && prevDist <= bestDist * (1 + temporalWeight * 1.5)) {
          finalCluster = p;
        }
      }

      assignments[idx] = finalCluster;
      counts[finalCluster]++;
    }
  }

  return { assignments, counts };
}

function renderSegmentation(image, assignments, options) {
  const { totalClusters, modelType, model, displayMode, overlayAlpha } = options;
  const out = new Uint8ClampedArray(image.width * image.height * 4);

  for (let y = 0; y < image.height; y++) {
    for (let x = 0; x < image.width; x++) {
      const idx = y * image.width + x;
      const srcIdx = idx * 4;
      const cluster = assignments[idx];
      const clusterColor = getClusterColor(cluster, totalClusters);
      const proto = modelType === "som" ? model.weights[cluster] : model.centroids[cluster];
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
          Math.round((1 - overlayAlpha) * image.data[srcIdx] + overlayAlpha * clusterColor[0]),
          Math.round((1 - overlayAlpha) * image.data[srcIdx + 1] + overlayAlpha * clusterColor[1]),
          Math.round((1 - overlayAlpha) * image.data[srcIdx + 2] + overlayAlpha * clusterColor[2])
        ];
      }

      out[srcIdx] = color[0];
      out[srcIdx + 1] = color[1];
      out[srcIdx + 2] = color[2];
      out[srcIdx + 3] = 255;
    }
  }

  return out;
}

function countAssignments(assignments, k) {
  const counts = Array(k).fill(0);
  for (let i = 0; i < assignments.length; i++) counts[assignments[i]]++;
  return counts;
}

function applyMajorityFilter(assignments, width, height) {
  const out = new Uint16Array(assignments.length);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const map = new Map();

      for (let ky = -1; ky <= 1; ky++) {
        for (let kx = -1; kx <= 1; kx++) {
          const nx = x + kx;
          const ny = y + ky;
          if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;

          const id = assignments[ny * width + nx];
          map.set(id, (map.get(id) || 0) + 1);
        }
      }

      let bestId = assignments[y * width + x];
      let bestCount = -1;

      for (const [id, count] of map.entries()) {
        if (count > bestCount) {
          bestCount = count;
          bestId = id;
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
        const current = queue[q++];
        const cx = current % width;
        const cy = Math.floor(current / width);

        area++;
        xSum += cx;
        ySum += cy;
        if (cx < xMin) xMin = cx;
        if (cx > xMax) xMax = cx;
        if (cy < yMin) yMin = cy;
        if (cy > yMax) yMax = cy;

        const neighbors = [
          [cx - 1, cy],
          [cx + 1, cy],
          [cx, cy - 1],
          [cx, cy + 1]
        ];

        for (const [nx, ny] of neighbors) {
          if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
          const ni = ny * width + nx;
          if (visited[ni]) continue;
          if (assignments[ni] !== cluster) continue;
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

function blurRGB(data, width, height) {
  const src = new Uint8ClampedArray(data);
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
      const outIdx = (y * width + x) * 4;
      data[outIdx] = Math.round(sr / 9);
      data[outIdx + 1] = Math.round(sg / 9);
      data[outIdx + 2] = Math.round(sb / 9);
      data[outIdx + 3] = 255;
    }
  }
}

function drawVerticalDivider(data, width, height, xPos) {
  for (let y = 0; y < height; y++) {
    const idx = (y * width + xPos) * 4;
    data[idx] = 255;
    data[idx + 1] = 255;
    data[idx + 2] = 255;
    data[idx + 3] = 255;
  }
}

function getPixelFeatures(image, x, y, featureMode) {
  const idx = (y * image.width + x) * 4;
  const d = image.data;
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

function euclideanDistanceSq(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return s;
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

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}