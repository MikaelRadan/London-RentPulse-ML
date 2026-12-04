/* ============================================================================
   London RentPulse ML — Geospatial & Conformal Studio Engine (v3.0 Final Lock)
   ============================================================================ */

const STATE = {
  analytics: null,
  boroughMap: {},
  selectedBorough: "Westminster",
  activeLayer: "price",
  activeTab: "map",
  map: null,
  geoLayer: null,
  markersLayer: null,
  charts: {},
  sortCol: "price_rank",
  sortAsc: true,
  lastPrediction: null,
  selectedAmenities: new Set([
    "Wifi",
    "Kitchen",
    "Washer",
    "TV",
    "Dedicated workspace",
  ]),
};

const PALETTE = {
  crimsonDeep: "#9b0e27",
  crimsonBright: "#c41434",
  crimsonText: "#e63956",
  tealDeep: "#0f766e",
  teal: "#14b8a6",
  ochreDeep: "#b47b1b",
  ochre: "#d49b35",
  steelDeep: "#2e739b",
  steel: "#56b4e9",
  titanium: "#94a3b8",
  slateDim: "#64748b",
  slateLow: [28, 36, 48],
};

// Unified 7-Domain Color System (Shared across Importance Chart & Top-10 Predictor Cards)
const DOMAIN_COLORS = {
  "Size & Capacity": PALETTE.crimsonBright,
  "Spatial & Landmarks": PALETTE.ochre,
  "Room & Property": PALETTE.steel,
  "Amenities & Luxury": PALETTE.teal,
  "MPS Crime & ONS": "#e08e26",
  "Booking & Host": PALETTE.titanium,
  "Borough OHE": PALETTE.slateDim,
};

const ALL_AMENITIES = [
  "Wifi",
  "Kitchen",
  "Washer",
  "Dryer",
  "Air conditioning",
  "Dishwasher",
  "TV",
  "Dedicated workspace",
  "Self check-in",
  "Gym",
  "Elevator",
  "Patio or balcony",
  "Free parking on premises",
];

const PROPERTY_TYPES_BY_ROOM = {
  "Entire home/apt": [
    "Entire rental unit",
    "Entire condo",
    "Entire home",
    "Entire townhouse",
    "Entire loft",
  ],
  "Private room": [
    "Private room in home",
    "Private room in rental unit",
    "Private room in condo",
    "Private room in townhouse",
  ],
  "Shared room": ["Shared room in home", "Shared room in hostel"],
  "Hotel room": ["Room in boutique hotel", "Room in hotel", "Room in aparthotel"],
};

// 4 Completely Distinct Layer Color Themes
const LAYER_META = {
  price: {
    key: "bench_1bed_gbp",
    title: "💷 Benchmark 1-Bed Nightly Rate",
    top5Title: "🏆 Top 5 Priciest (1-Bed)",
    colorLow: PALETTE.slateLow,
    colorHigh: [196, 20, 52],
    midHex: "#8a1228",
    accent: PALETTE.crimsonBright,
    fmt: (v) => `£${Math.round(v).toLocaleString()}`,
  },
  luxury: {
    key: "bench_luxury_gbp",
    title: "💎 Benchmark 3-Bed Luxury Rate",
    top5Title: "🏆 Top 5 Luxury (3-Bed)",
    colorLow: PALETTE.slateLow,
    colorHigh: [86, 180, 233],
    midHex: "#2e739b",
    accent: PALETTE.steel,
    fmt: (v) => `£${Math.round(v).toLocaleString()}`,
  },
  crime: {
    key: "crime_metric",
    title: "🚨 MPS Recorded Crime (12 Months)",
    top5Title: "⚠️ Highest MPS Crime (12m)",
    colorLow: PALETTE.slateLow,
    colorHigh: [212, 155, 53],
    midHex: "#9a6b1e",
    accent: PALETTE.ochre,
    fmt: (v) => (v != null ? Math.round(v).toLocaleString() : "N/A"),
  },
  listings: {
    key: "n_train_listings",
    title: "🏘️ Airbnb Inventory (Train Listings)",
    top5Title: "📦 Top 5 Highest-Supply",
    colorLow: PALETTE.slateLow,
    colorHigh: [20, 184, 166],
    midHex: "#0f766e",
    accent: PALETTE.teal,
    fmt: (v) => Math.round(v).toLocaleString(),
  },
};

function formatSignedGBP(val, decimals = 2) {
  const absStr = Math.abs(val).toFixed(decimals);
  if (Math.abs(val) < 0.005) return "£0.00";
  return `${val > 0 ? "+" : "-"}£${absStr}`;
}

function formatSignedIntGBP(val) {
  const absStr = Math.abs(Math.round(val)).toLocaleString();
  return `${val >= 0 ? "+" : "-"}£${absStr}`;
}

function wrapTwoLines(text, maxLine = 26) {
  if (text.length <= maxLine) return text;
  const idx = text.lastIndexOf(" ", maxLine);
  if (idx <= 8) return text;
  return `${text.slice(0, idx)}\n${text.slice(idx + 1)}`;
}

function lerpColor(rgbA, rgbB, t) {
  const clamped = Math.max(0, Math.min(1, t));
  const r = Math.round(rgbA[0] + (rgbB[0] - rgbA[0]) * clamped);
  const g = Math.round(rgbA[1] + (rgbB[1] - rgbA[1]) * clamped);
  const b = Math.round(rgbA[2] + (rgbB[2] - rgbA[2]) * clamped);
  return `rgb(${r}, ${g}, ${b})`;
}

function getOrInitChart(id) {
  const el = document.getElementById(id);
  if (!el) return null;
  if (!STATE.charts[id]) {
    STATE.charts[id] = echarts.init(el, null, { renderer: "canvas" });
  }
  return STATE.charts[id];
}

function resizeAllCharts() {
  Object.values(STATE.charts).forEach((c) => {
    try {
      c.resize();
    } catch (_) {}
  });
}

/* ============================================================================
   1. INITIALIZATION & CURSOR SPOTLIGHT
   ============================================================================ */
document.addEventListener("DOMContentLoaded", async () => {
  if (window.lucide) window.lucide.createIcons();

  document.addEventListener("mousemove", (e) => {
    document.querySelectorAll(".glass-card.spotlight").forEach((card) => {
      const rect = card.getBoundingClientRect();
      card.style.setProperty("--mx", `${e.clientX - rect.left}px`);
      card.style.setProperty("--my", `${e.clientY - rect.top}px`);
    });
  });

  bindNavigation();
  bindStudioControls();

  const res = await fetch("/analytics");
  STATE.analytics = await res.json();
  STATE.analytics.boroughs.forEach((b) => {
    STATE.boroughMap[b.borough] = b;
  });

  populateBoroughDropdowns();
  initLondonMap();
  updateMapLayer("price");
  selectBorough("Westminster", false);
  renderAnalyticsTab();
  await runLivePrediction();

  window.addEventListener("resize", () => {
    resizeAllCharts();
    if (STATE.map) STATE.map.invalidateSize();
  });
});

function bindNavigation() {
  document.querySelectorAll(".nav-pill").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // Two-tone Shield Jump Buttons in Guide Tab
  document.querySelectorAll(".shield-btn[data-jump]").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.jump));
  });

  document.querySelectorAll(".dock-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".dock-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      updateMapLayer(btn.dataset.layer);
    });
  });

  document.getElementById("insp-borough-select").addEventListener("change", (e) => {
    selectBorough(e.target.value, true);
  });

  document.getElementById("btn-open-studio").addEventListener("click", () => {
    const sel = document.getElementById("inp-borough");
    sel.value = STATE.selectedBorough;
    switchTab("studio");
    runLivePrediction();
  });

  document.getElementById("btn-sync-whatif").addEventListener("click", () => {
    runWhatIfSimulation();
  });
}

function switchTab(tabName) {
  STATE.activeTab = tabName;
  document.querySelectorAll(".nav-pill").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabName}`);
  });

  setTimeout(() => {
    if (tabName === "map" && STATE.map) {
      STATE.map.invalidateSize();
    }
    if (tabName === "whatif") {
      runWhatIfSimulation();
    }
    resizeAllCharts();
  }, 60);
}

/* ============================================================================
   2. TAB 1 — WATERMARK-FREE DARK LONDON MAP (LEAFLET + OSM + GEOJSON)
   ============================================================================ */
function initLondonMap() {
  STATE.map = L.map("london-map", {
    center: [51.505, -0.115],
    zoom: 11,
    minZoom: 10,
    maxZoom: 15,
    zoomControl: false,
  });

  // 100% free, zero-API-key OpenStreetMap tiles darkened via CSS filter on .leaflet-tile-pane
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: "&copy; OpenStreetMap contributors",
    maxZoom: 19,
  }).addTo(STATE.map);

  STATE.markersLayer = L.layerGroup().addTo(STATE.map);
}

function updateMapLayer(layerKey) {
  STATE.activeLayer = layerKey;
  const meta = LAYER_META[layerKey];
  const boroughs = STATE.analytics.boroughs;
  const vals = boroughs.map((b) => b[meta.key]).filter((v) => v != null);
  const minVal = Math.min(...vals);
  const maxVal = Math.max(...vals);
  const medVal = vals.slice().sort((a, b) => a - b)[Math.floor(vals.length / 2)];

  document.getElementById("map-metric-title").textContent = meta.title;
  document.getElementById("map-metric-hero").textContent = meta.fmt(medVal);
  document.getElementById("map-metric-sub").textContent = `London Median · Range ${meta.fmt(minVal)} – ${meta.fmt(maxVal)}`;
  document.getElementById("top5-title").textContent = meta.top5Title;
  document.getElementById("dist-range-label").textContent = `${meta.fmt(minVal)} – ${meta.fmt(maxVal)}`;

  // Sync dynamic bottom dock legend dots to active layer color
  const midDot = document.querySelector(".legend-dot.mid");
  const highDot = document.querySelector(".legend-dot.high");
  if (midDot) midDot.style.background = meta.midHex;
  if (highDot) {
    highDot.style.background = meta.accent;
    highDot.style.boxShadow = `0 0 8px ${meta.accent}`;
  }

  // Top-5 progress bars
  const sorted = [...boroughs].sort((a, b) => (b[meta.key] || 0) - (a[meta.key] || 0));
  const top5 = sorted.slice(0, 5);
  const top5Container = document.getElementById("map-top5-list");
  top5Container.innerHTML = top5
    .map((b) => {
      const pct = maxVal > 0 ? Math.max(8, ((b[meta.key] || 0) / maxVal) * 100) : 0;
      return `
        <div class="rank-bar-item" data-borough="${b.borough}">
          <div class="rank-bar-head">
            <span>${b.borough}</span>
            <strong class="mono">${meta.fmt(b[meta.key])}</strong>
          </div>
          <div class="rank-bar-track">
            <div class="rank-bar-fill" style="width:${pct.toFixed(1)}%; background:${meta.accent}; box-shadow: 0 0 10px ${meta.accent};"></div>
          </div>
        </div>
      `;
    })
    .join("");

  top5Container.querySelectorAll(".rank-bar-item").forEach((el) => {
    el.addEventListener("click", () => selectBorough(el.dataset.borough, true));
  });

  // Left Mini 32-Borough Distribution Bars
  const distChart = getOrInitChart("map-dist-chart");
  if (distChart) {
    const asc = [...boroughs].sort((a, b) => (a[meta.key] || 0) - (b[meta.key] || 0));
    distChart.setOption({
      tooltip: {
        trigger: "axis",
        backgroundColor: "rgba(10,12,18,0.96)",
        borderColor: meta.accent,
        textStyle: { color: "#f8fafc", fontSize: 11 },
        formatter: (params) => `<strong>${params[0].name}</strong><br/>${meta.fmt(params[0].value)}`,
      },
      grid: { left: 2, right: 2, top: 8, bottom: 4 },
      xAxis: { type: "category", show: false, data: asc.map((b) => b.borough) },
      yAxis: { type: "value", show: false },
      series: [
        {
          type: "bar",
          barWidth: "68%",
          data: asc.map((b) => ({
            value: b[meta.key] || 0,
            itemStyle: {
              borderRadius: [3, 3, 0, 0],
              color: b.borough === STATE.selectedBorough ? "#ffffff" : meta.accent,
              opacity: b.borough === STATE.selectedBorough ? 1 : 0.78,
            },
          })),
        },
      ],
    });
  }

  // GeoJSON Polygons
  if (STATE.geoLayer) STATE.map.removeLayer(STATE.geoLayer);
  if (STATE.analytics.geojson) {
    STATE.geoLayer = L.geoJSON(STATE.analytics.geojson, {
      style: (feature) => {
        const bName = feature.properties.borough;
        const rec = STATE.boroughMap[bName];
        const v = rec ? rec[meta.key] : minVal;
        const norm = maxVal > minVal ? (v - minVal) / (maxVal - minVal) : 0.5;
        const isSel = bName === STATE.selectedBorough;
        return {
          fillColor: lerpColor(meta.colorLow, meta.colorHigh, norm),
          fillOpacity: isSel ? 0.72 : 0.34 + norm * 0.32,
          color: isSel ? "#ffffff" : "rgba(255, 255, 255, 0.25)",
          weight: isSel ? 2.4 : 1,
        };
      },
      onEachFeature: (feature, layer) => {
        const bName = feature.properties.borough;
        const rec = STATE.boroughMap[bName];
        if (!rec) return;

        layer.bindTooltip(
          `<div style="font-weight:700;font-size:12px;margin-bottom:3px;">📍 ${bName} <span style="color:${PALETTE.crimsonText};">#${rec.price_rank}</span></div>
           <div style="font-size:11px;color:#cbd5e1;">
             🏠 1-Bed: <strong>£${Math.round(rec.bench_1bed_gbp)}</strong> · 💎 Luxury: <strong style="color:${PALETTE.steel};">£${Math.round(rec.bench_luxury_gbp)}</strong><br/>
             🚨 Crime 12m: <strong style="color:${PALETTE.ochre};">${rec.crime_metric ? Math.round(rec.crime_metric).toLocaleString() : "N/A"}</strong> · 🏘️ Listings: <strong style="color:${PALETTE.teal};">${rec.n_train_listings.toLocaleString()}</strong>
           </div>`,
          { sticky: true, className: "rentpulse-tooltip" }
        );

        layer.on({
          mouseover: (e) => {
            if (bName !== STATE.selectedBorough) {
              e.target.setStyle({ weight: 2, color: meta.accent, fillOpacity: 0.72 });
            }
          },
          mouseout: () => {
            if (STATE.geoLayer) STATE.geoLayer.resetStyle(layer);
          },
          click: () => selectBorough(bName, false),
        });
      },
    }).addTo(STATE.map);
  }

  // Centroid Radar Nodes
  STATE.markersLayer.clearLayers();
  boroughs.forEach((b) => {
    const v = b[meta.key] || minVal;
    const norm = maxVal > minVal ? (v - minVal) / (maxVal - minVal) : 0.5;
    const isSel = b.borough === STATE.selectedBorough;

    const circle = L.circleMarker([b.lat, b.lon], {
      radius: isSel ? 8.5 : 4 + norm * 4.5,
      color: isSel ? "#ffffff" : meta.accent,
      weight: isSel ? 2.5 : 1.2,
      fillColor: meta.accent,
      fillOpacity: isSel ? 0.96 : 0.78,
    });
    circle.on("click", () => selectBorough(b.borough, false));
    circle.addTo(STATE.markersLayer);
  });
}

function selectBorough(bName, flyTo = false) {
  const rec = STATE.boroughMap[bName];
  if (!rec) return;
  STATE.selectedBorough = bName;

  document.getElementById("insp-name").textContent = rec.borough;
  document.getElementById("insp-rank").textContent = `#${rec.price_rank} / 32`;
  const inspSel = document.getElementById("insp-borough-select");
  if (inspSel && inspSel.value !== rec.borough) inspSel.value = rec.borough;

  document.getElementById("insp-dist").textContent = `📌 ${rec.dist_center_km} km to Center`;
  document.getElementById("insp-pop").textContent = rec.pop_metric
    ? `👥 Pop 2025: ${Math.round(rec.pop_metric).toLocaleString()}`
    : "👥 Pop 2025: N/A";
  document.getElementById("insp-1bed").textContent = `£${Math.round(rec.bench_1bed_gbp)}`;
  document.getElementById("insp-pi90").textContent = `£${Math.round(rec.bench_1bed_pi90[0])} – £${Math.round(rec.bench_1bed_pi90[1])}`;
  document.getElementById("insp-listings").textContent = rec.n_train_listings.toLocaleString();
  document.getElementById("insp-crime").textContent = rec.crime_metric
    ? Math.round(rec.crime_metric).toLocaleString()
    : "N/A";

  document.getElementById("insp-priv").textContent = `£${Math.round(rec.bench_private_gbp)}`;
  document.getElementById("insp-mid").textContent = `£${Math.round(rec.bench_1bed_gbp)}`;
  document.getElementById("insp-lux").textContent = `£${Math.round(rec.bench_luxury_gbp)}`;
  document.getElementById("cta-borough-name").textContent = rec.borough;

  const tierChart = getOrInitChart("insp-tier-chart");
  if (tierChart) {
    tierChart.setOption({
      grid: { left: 10, right: 16, top: 10, bottom: 20, containLabel: true },
      xAxis: {
        type: "category",
        data: ["Private", "1-Bed Flat", "3-Bed Lux"],
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: "#94a3b8", fontSize: 10 },
      },
      yAxis: { type: "value", show: false },
      tooltip: {
        trigger: "axis",
        backgroundColor: "rgba(10,12,18,0.96)",
        borderColor: PALETTE.crimsonBright,
        textStyle: { color: "#fff", fontSize: 11 },
        formatter: (p) => `${p[0].name}: <strong>£${p[0].value}/night</strong>`,
      },
      series: [
        {
          type: "bar",
          barWidth: 28,
          data: [
            { value: Math.round(rec.bench_private_gbp), itemStyle: { color: PALETTE.steel, borderRadius: [6, 6, 0, 0] } },
            { value: Math.round(rec.bench_1bed_gbp), itemStyle: { color: PALETTE.crimsonBright, borderRadius: [6, 6, 0, 0] } },
            { value: Math.round(rec.bench_luxury_gbp), itemStyle: { color: PALETTE.teal, borderRadius: [6, 6, 0, 0] } },
          ],
        },
      ],
    });
  }

  updateMapLayer(STATE.activeLayer);
  if (flyTo && STATE.map) {
    STATE.map.flyTo([rec.lat, rec.lon], 12, { duration: 0.7 });
  }
}

/* ============================================================================
   3. TAB 2 — PRICE STUDIO (LIVE POST /predict)
   ============================================================================ */
function populateBoroughDropdowns() {
  const names = STATE.analytics.boroughs.map((b) => b.borough).sort();
  const optionsHtml = names
    .map((n) => {
      const r = STATE.boroughMap[n];
      return `<option value="${n}">${n} (#${r.price_rank} · £${Math.round(r.bench_1bed_gbp)})</option>`;
    })
    .join("");
  const plainHtml = names.map((n) => `<option value="${n}">${n}</option>`).join("");

  const studioSel = document.getElementById("inp-borough");
  studioSel.innerHTML = plainHtml;
  studioSel.value = names.includes("Camden") ? "Camden" : names[0];

  const inspSel = document.getElementById("insp-borough-select");
  inspSel.innerHTML = optionsHtml;
  inspSel.value = "Westminster";
}

function syncPropertyTypeOptions(roomType) {
  const sel = document.getElementById("inp-property-type");
  const opts = PROPERTY_TYPES_BY_ROOM[roomType] || ["Entire rental unit"];
  sel.innerHTML = opts.map((o) => `<option value="${o}">${o}</option>`).join("");
}

function bindStudioControls() {
  const container = document.getElementById("amenity-chips-container");
  container.innerHTML = ALL_AMENITIES.map(
    (am) => `
      <button type="button" class="amenity-chip ${STATE.selectedAmenities.has(am) ? "active" : ""}" data-amenity="${am}">
        ${am}
      </button>
    `
  ).join("");

  container.querySelectorAll(".amenity-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const am = chip.dataset.amenity;
      if (STATE.selectedAmenities.has(am)) {
        STATE.selectedAmenities.delete(am);
        chip.classList.remove("active");
      } else {
        STATE.selectedAmenities.add(am);
        chip.classList.add("active");
      }
      document.getElementById("amenities-count-lbl").textContent = `${STATE.selectedAmenities.size} selected`;
      schedulePredict();
    });
  });

  syncPropertyTypeOptions("Entire home/apt");
  document.querySelectorAll("#room-type-group .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#room-type-group .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      syncPropertyTypeOptions(btn.dataset.value);
      schedulePredict();
    });
  });

  ["inp-borough", "inp-property-type", "inp-bathrooms", "inp-bedrooms", "inp-beds", "inp-min-nights"].forEach((id) => {
    document.getElementById(id).addEventListener("change", schedulePredict);
  });

  const accSlider = document.getElementById("inp-accommodates");
  accSlider.addEventListener("input", () => {
    document.getElementById("val-accommodates").textContent = `${accSlider.value} Guests`;
    schedulePredict();
  });

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
  });
}

function applyPreset(name) {
  const presets = {
    budget: {
      borough: "Croydon",
      room_type: "Private room",
      bathrooms: "1 shared bath",
      accommodates: 2,
      bedrooms: 1,
      beds: 1,
      min_nights: 2,
      amenities: ["Wifi", "Washer"],
    },
    mid: {
      borough: "Hackney",
      room_type: "Entire home/apt",
      bathrooms: "1 bath",
      accommodates: 2,
      bedrooms: 1,
      beds: 1,
      min_nights: 2,
      amenities: ["Wifi", "Kitchen", "Washer", "TV", "Dedicated workspace"],
    },
    luxury: {
      borough: "Westminster",
      room_type: "Entire home/apt",
      bathrooms: "2.5 baths",
      accommodates: 6,
      bedrooms: 3,
      beds: 3,
      min_nights: 3,
      amenities: ["Wifi", "Kitchen", "Air conditioning", "Dishwasher", "Gym", "Elevator", "Patio or balcony"],
    },
  };
  const p = presets[name];
  if (!p) return;

  document.getElementById("inp-borough").value = p.borough;
  document.querySelectorAll("#room-type-group .seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.value === p.room_type);
  });
  syncPropertyTypeOptions(p.room_type);
  document.getElementById("inp-bathrooms").value = p.bathrooms;
  document.getElementById("inp-accommodates").value = p.accommodates;
  document.getElementById("val-accommodates").textContent = `${p.accommodates} Guests`;
  document.getElementById("inp-bedrooms").value = p.bedrooms;
  document.getElementById("inp-beds").value = p.beds;
  document.getElementById("inp-min-nights").value = p.min_nights;

  STATE.selectedAmenities = new Set(p.amenities);
  document.querySelectorAll(".amenity-chip").forEach((chip) => {
    chip.classList.toggle("active", STATE.selectedAmenities.has(chip.dataset.amenity));
  });
  document.getElementById("amenities-count-lbl").textContent = `${STATE.selectedAmenities.size} selected`;

  runLivePrediction();
}

function getCurrentPayload() {
  const activeRoomBtn = document.querySelector("#room-type-group .seg-btn.active");
  const room_type = activeRoomBtn ? activeRoomBtn.dataset.value : "Entire home/apt";
  return {
    borough: document.getElementById("inp-borough").value,
    room_type,
    property_type: document.getElementById("inp-property-type").value,
    accommodates: Number(document.getElementById("inp-accommodates").value),
    bedrooms: Number(document.getElementById("inp-bedrooms").value),
    beds: Number(document.getElementById("inp-beds").value),
    bathrooms_text: document.getElementById("inp-bathrooms").value,
    amenities: JSON.stringify(Array.from(STATE.selectedAmenities)),
    minimum_nights: Number(document.getElementById("inp-min-nights").value),
    maximum_nights: 180,
  };
}

let predictTimer = null;
function schedulePredict() {
  clearTimeout(predictTimer);
  predictTimer = setTimeout(runLivePrediction, 140);
}

async function runLivePrediction() {
  const payload = getCurrentPayload();
  const t0 = performance.now();
  const res = await fetch("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  const ms = Math.max(1, Math.round(performance.now() - t0));

  STATE.lastPrediction = { payload, data };
  document.getElementById("global-latency").textContent = `${ms} ms`;
  document.getElementById("studio-latency-badge").textContent = `${ms} ms`;

  const cautionEl = document.getElementById("studio-caution-banner");
  if (data.caution_note) {
    cautionEl.style.display = "flex";
    document.getElementById("studio-caution-text").textContent = data.caution_note;
  } else {
    cautionEl.style.display = "none";
  }

  document.getElementById("out-median-gbp").textContent = `£${data.pred_median_gbp.toFixed(2)}`;
  document.getElementById("out-monthly-est").textContent = `~£${Math.round(data.pred_median_gbp * 21).toLocaleString()} / mo @ 70%`;
  document.getElementById("out-mean-gbp").textContent = `£${data.pred_mean_gbp.toFixed(2)}`;
  document.getElementById("out-jensen-diff").textContent = formatSignedGBP(data.pred_mean_gbp - data.pred_median_gbp, 2);
  document.getElementById("out-pi90-range").textContent = `£${Math.round(data.pi90_lo_gbp)} – £${Math.round(data.pi90_hi_gbp)}`;
  document.getElementById("out-pi80-range").textContent = `£${Math.round(data.pi80_lo_gbp)} – £${Math.round(data.pi80_hi_gbp)}`;
  document.getElementById("out-engine-std").textContent = `Spread ±£${data.member_std_gbp.toFixed(2)}`;
  document.getElementById("insight-borough-tag").textContent = `📍 ${payload.borough}`;

  renderConformalRangeChart(data);
  renderEngineConcentricRings(data);
  renderEngineTable(data);
  renderSmartInsights(payload, data);
}

function renderConformalRangeChart(d) {
  const chart = getOrInitChart("studio-conformal-chart");
  if (!chart) return;

  const minX = Math.max(0, Math.floor((d.pi90_lo_gbp * 0.72) / 10) * 10);
  const maxX = Math.ceil((d.pi90_hi_gbp * 1.18) / 10) * 10;

  chart.setOption({
    tooltip: {
      trigger: "item",
      backgroundColor: "rgba(10,12,18,0.96)",
      borderColor: PALETTE.steel,
      textStyle: { color: "#f8fafc", fontSize: 12 },
    },
    grid: { left: 108, right: 56, top: 24, bottom: 32 },
    xAxis: {
      type: "value",
      min: minX,
      max: maxX,
      axisLabel: { color: "#94a3b8", formatter: "£{value}", fontFamily: "JetBrains Mono", fontSize: 11 },
      splitLine: { lineStyle: { color: "rgba(255,255,255,0.06)" } },
    },
    yAxis: {
      type: "category",
      data: ["90% Conformal", "80% Conformal", "Ensemble Point", "3 GBDT Members"],
      axisLine: { show: false },
      axisTick: { show: false },
      axisLabel: { color: "#cbd5e1", fontSize: 11, fontWeight: 600 },
    },
    series: [
      {
        type: "custom",
        name: "Intervals",
        renderItem: (params, api) => {
          const yIdx = api.value(0);
          const loVal = api.value(1);
          const hiVal = api.value(2);
          const start = api.coord([loVal, yIdx]);
          const end = api.coord([hiVal, yIdx]);
          const h = yIdx === 0 ? 18 : 14;
          return {
            type: "group",
            children: [
              {
                type: "rect",
                shape: { x: start[0], y: start[1] - h / 2, width: Math.max(4, end[0] - start[0]), height: h, r: 7 },
                style: {
                  fill: yIdx === 0 ? "rgba(86, 180, 233, 0.24)" : "rgba(86, 180, 233, 0.62)",
                  stroke: PALETTE.steel,
                  lineWidth: 1.2,
                },
              },
              {
                type: "text",
                style: {
                  text: `£${Math.round(loVal)}`,
                  x: start[0] - 6,
                  y: start[1],
                  textAlign: "right",
                  textVerticalAlign: "middle",
                  fill: "#94a3b8",
                  font: "600 10.5px 'JetBrains Mono', monospace",
                },
              },
              {
                type: "text",
                style: {
                  text: `£${Math.round(hiVal)}`,
                  x: end[0] + 6,
                  y: end[1],
                  textAlign: "left",
                  textVerticalAlign: "middle",
                  fill: "#cbd5e1",
                  font: "600 10.5px 'JetBrains Mono', monospace",
                },
              },
            ],
          };
        },
        tooltip: {
          formatter: (p) =>
            `<strong>${p.value[0] === 0 ? "90% Conformal Band" : "80% Conformal Band"}</strong><br/>£${p.value[1].toFixed(0)} – £${p.value[2].toFixed(0)}`,
        },
        data: [
          [0, d.pi90_lo_gbp, d.pi90_hi_gbp],
          [1, d.pi80_lo_gbp, d.pi80_hi_gbp],
        ],
      },
      {
        type: "scatter",
        name: "Median & Calibrated Mean",
        symbolSize: 13,
        data: [
          {
            value: [d.pred_median_gbp, 2],
            name: "Ensemble Median",
            symbol: "diamond",
            itemStyle: { color: PALETTE.crimsonBright, shadowBlur: 12, shadowColor: PALETTE.crimsonBright },
            label: { show: true, position: "top", formatter: `£${d.pred_median_gbp.toFixed(0)}`, color: "#fff", fontFamily: "JetBrains Mono", fontSize: 11 },
          },
          {
            value: [d.pred_mean_gbp, 2],
            name: "Calibrated Mean",
            symbol: "circle",
            itemStyle: { color: PALETTE.ochre },
          },
        ],
        tooltip: { formatter: (p) => `<strong>${p.name}</strong><br/>£${p.value[0].toFixed(2)}` },
      },
      {
        type: "scatter",
        name: "GBDT Engines",
        symbolSize: 10,
        data: [
          { value: [d.pred_xgb_gbp, 3], name: "XGBoost (44%)", itemStyle: { color: PALETTE.crimsonText } },
          { value: [d.pred_cat_gbp, 3], name: "CatBoost (36%)", itemStyle: { color: PALETTE.teal } },
          { value: [d.pred_lgb_gbp, 3], name: "LightGBM (20%)", itemStyle: { color: PALETTE.steel } },
        ],
        tooltip: { formatter: (p) => `<strong>${p.name}</strong><br/>£${p.value[0].toFixed(2)}` },
      },
    ],
  });
}

function renderEngineConcentricRings(d) {
  const chart = getOrInitChart("studio-engine-ring");
  if (!chart) return;

  const maxEngine = Math.max(d.pred_xgb_gbp, d.pred_cat_gbp, d.pred_lgb_gbp) * 1.18;

  chart.setOption({
    title: {
      text: `£${Math.round(d.pred_median_gbp)}`,
      subtext: "Median",
      left: "center",
      top: "37%",
      itemGap: 2,
      textStyle: { color: "#f8fafc", fontSize: 18, fontWeight: 800, fontFamily: "JetBrains Mono" },
      subtextStyle: { color: "#94a3b8", fontSize: 10, fontFamily: "Inter" },
    },
    polar: { radius: ["44%", "92%"] },
    angleAxis: { max: maxEngine, startAngle: 90, show: false },
    radiusAxis: {
      type: "category",
      data: ["LightGBM (20%)", "CatBoost (36%)", "XGBoost (44%)"],
      show: false,
    },
    tooltip: {
      backgroundColor: "rgba(10,12,18,0.96)",
      borderColor: PALETTE.crimsonBright,
      textStyle: { color: "#fff", fontSize: 12 },
      formatter: (p) => `<strong>${p.name}</strong><br/>Predicted: £${p.value.toFixed(2)}`,
    },
    series: [
      {
        type: "bar",
        coordinateSystem: "polar",
        roundCap: true,
        barWidth: 11,
        showBackground: true,
        backgroundStyle: { color: "rgba(255,255,255,0.06)" },
        data: [
          { value: d.pred_lgb_gbp, itemStyle: { color: PALETTE.steel } },
          { value: d.pred_cat_gbp, itemStyle: { color: PALETTE.teal } },
          { value: d.pred_xgb_gbp, itemStyle: { color: PALETTE.crimsonBright } },
        ],
      },
    ],
  });

  const legendItems = [
    { name: "XGB 44%", val: d.pred_xgb_gbp, color: PALETTE.crimsonBright },
    { name: "CAT 36%", val: d.pred_cat_gbp, color: PALETTE.teal },
    { name: "LGB 20%", val: d.pred_lgb_gbp, color: PALETTE.steel },
  ];
  document.getElementById("engine-ring-legend").innerHTML = legendItems
    .map(
      (item) => `
      <div class="ring-legend-item">
        <div class="ring-legend-head">
          <span class="ring-dot" style="background:${item.color};"></span>
          <span>${item.name}</span>
        </div>
        <span class="ring-legend-val mono">£${item.val.toFixed(1)}</span>
      </div>
    `
    )
    .join("");
}

function renderEngineTable(d) {
  const med = d.pred_median_gbp;
  const rows = [
    { name: "Ensemble Weighted Median", role: "Primary (100% Log Blend)", val: d.pred_median_gbp, accent: true },
    { name: "Mean-Calibrated Estimate", role: "Jensen Scalar (α = 1.0723)", val: d.pred_mean_gbp },
    { name: "XGBoost (Lossguide63)", role: "44% Simplex Weight", val: d.pred_xgb_gbp },
    { name: "CatBoost (DeepDepth8)", role: "36% Simplex Weight", val: d.pred_cat_gbp },
    { name: "LightGBM (SlowReg63)", role: "20% Simplex Weight", val: d.pred_lgb_gbp },
  ];

  document.getElementById("studio-engine-tbody").innerHTML = rows
    .map((r) => {
      const diff = r.val - med;
      const diffStr = Math.abs(diff) < 0.01 ? "Baseline" : formatSignedGBP(diff, 2);
      return `
        <tr>
          <td><strong class="${r.accent ? "crimson-text" : ""}">${r.name}</strong></td>
          <td class="muted">${r.role}</td>
          <td class="num mono"><strong>£${r.val.toFixed(2)}</strong></td>
          <td class="num mono ${diff > 0.005 ? "teal-text" : diff < -0.005 ? "steel-text" : "muted"}">${diffStr}</td>
        </tr>
      `;
    })
    .join("");
}

function renderSmartInsights(payload, d) {
  const bRec = STATE.boroughMap[payload.borough];
  const insights = [];

  if (bRec) {
    const relPct = (((d.pred_median_gbp - bRec.bench_1bed_gbp) / bRec.bench_1bed_gbp) * 100).toFixed(0);
    insights.push(
      `📍 <strong>${payload.borough}</strong> ranks <strong>#${bRec.price_rank} of 32</strong> in London (${bRec.dist_center_km} km from Central London). This configuration prices <strong>${Number(relPct) >= 0 ? "+" : ""}${relPct}%</strong> vs. the local 1-bed benchmark (£${Math.round(bRec.bench_1bed_gbp)}).`
    );
  }

  const spreadPct = ((d.member_std_gbp / d.pred_median_gbp) * 100).toFixed(1);
  insights.push(
    `🤝 <strong>Model Agreement:</strong> XGBoost, CatBoost, and LightGBM agree within <strong>±£${d.member_std_gbp.toFixed(1)} (${spreadPct}%)</strong> — indicating ${Number(spreadPct) < 8 ? "high cross-architecture confidence" : "moderate variance across tree families"}.`
  );

  const width90 = Math.round(d.pi90_hi_gbp - d.pi90_lo_gbp);
  insights.push(
    `🎯 <strong>Pricing Strategy:</strong> List near <strong>£${Math.round(d.pred_median_gbp)}</strong> for strong booking velocity, or test up to <strong>£${Math.round(d.pi80_hi_gbp)}</strong> during peak London weekends (90% conformal width: £${width90}).`
  );

  document.getElementById("studio-insights-list").innerHTML = insights.map((i) => `<li>${i}</li>`).join("");
}

/* ============================================================================
   4. TAB 3 — WHAT-IF LAB (UNIFIED 20n/mo · 240n/yr MATH)
   ============================================================================ */
async function runWhatIfSimulation() {
  const payload = getCurrentPayload();
  document.getElementById("whatif-active-desc").innerHTML =
    `Simulating ceteris-paribus upgrades for <strong>${payload.room_type}</strong> in <strong>${payload.borough}</strong> (${payload.accommodates} guests, ${payload.bedrooms} bed) via <code class="mono">POST /what-if</code>`;

  const res = await fetch("/what-if", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  const base = data.base_prediction.pred_median_gbp;
  const cfs = data.counterfactuals;

  const top = cfs[0] || { lever: "None", delta_gbp: 0, delta_pct: 0 };
  document.getElementById("wf-base-price").textContent = `£${base.toFixed(2)}`;
  document.getElementById("wf-top-lever").textContent = top.lever;
  document.getElementById("wf-max-uplift").textContent = formatSignedGBP(top.delta_gbp, 2);
  document.getElementById("wf-max-pct").textContent = `${top.delta_pct >= 0 ? "+" : ""}${top.delta_pct.toFixed(1)}% per night`;
  // Exact 12 x 20 nights = 240 nights/year mathematical alignment
  document.getElementById("wf-annual-gain").textContent = formatSignedIntGBP(top.delta_gbp * 240);

  const chart = getOrInitChart("whatif-bar-chart");
  if (chart) {
    chart.setOption({
      tooltip: {
        trigger: "axis",
        backgroundColor: "rgba(10,12,18,0.96)",
        borderColor: PALETTE.teal,
        textStyle: { color: "#fff", fontSize: 12 },
        formatter: (params) => {
          const item = cfs[params[0].dataIndex];
          return `<strong>${item.lever}</strong><br/>New Rate: £${item.new_gbp.toFixed(2)}<br/>Lift: <strong style="color:${PALETTE.teal};">${item.delta_pct >= 0 ? "+" : ""}${item.delta_pct.toFixed(1)}% (${formatSignedGBP(item.delta_gbp, 2)})</strong>`;
        },
      },
      grid: { left: 16, right: 118, top: 14, bottom: 26, containLabel: true },
      xAxis: {
        type: "value",
        axisLabel: { color: "#94a3b8", formatter: "{value}%", fontFamily: "JetBrains Mono", fontSize: 11 },
        splitLine: { lineStyle: { color: "rgba(255,255,255,0.06)" } },
      },
      yAxis: {
        type: "category",
        inverse: true,
        data: cfs.map((c) => wrapTwoLines(c.lever, 26)),
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: "#e2e8f0", fontSize: 11, fontWeight: 600, lineHeight: 15 },
      },
      series: [
        {
          type: "bar",
          barWidth: 22,
          data: cfs.map((c) => ({
            value: c.delta_pct,
            itemStyle: {
              borderRadius: [0, 7, 7, 0],
              color:
                c.delta_pct >= 0
                  ? new echarts.graphic.LinearGradient(0, 0, 1, 0, [
                      { offset: 0, color: PALETTE.tealDeep },
                      { offset: 1, color: PALETTE.teal },
                    ])
                  : PALETTE.crimsonBright,
            },
          })),
          label: {
            show: true,
            position: "right",
            color: "#e2e8f0",
            fontFamily: "JetBrains Mono",
            fontSize: 11,
            formatter: (p) => {
              const item = cfs[p.dataIndex];
              return `${item.delta_pct >= 0 ? "+" : ""}${item.delta_pct.toFixed(1)}% (${formatSignedIntGBP(item.delta_gbp)})`;
            },
          },
        },
      ],
    });
  }

  document.getElementById("whatif-tbody").innerHTML = cfs
    .map((c) => {
      const monthly = Math.round(c.delta_gbp * 20);
      const pos = c.delta_gbp >= 0;
      return `
        <tr>
          <td><strong>${c.lever}</strong></td>
          <td class="num mono muted">£${c.base_gbp.toFixed(2)}</td>
          <td class="num mono"><strong>£${c.new_gbp.toFixed(2)}</strong></td>
          <td class="num mono">
            <span class="delta-badge ${pos ? "teal" : "crimson"}">
              ${formatSignedGBP(c.delta_gbp, 2)} (${pos ? "+" : ""}${c.delta_pct.toFixed(1)}%)
            </span>
          </td>
          <td class="num mono ${pos ? "teal-text" : "crimson-text"}">
            <strong>${formatSignedIntGBP(monthly)}</strong>
          </td>
        </tr>
      `;
    })
    .join("");
}

/* ============================================================================
   5. TAB 4 — ANALYTICS & FORENSICS (DOMAIN-COLOR SYNCED)
   ============================================================================ */
function renderAnalyticsTab() {
  const A = STATE.analytics;

  renderSparkline("spark-rmse", [193.61, 123.34, 117.41, 116.80, 115.34, 108.15], PALETTE.crimsonText);
  renderSparkline("spark-mae", [105.0, 65.32, 61.73, 61.55, 57.09, 30.40], "#f1f5f9");
  renderSparkline("spark-cov", [90.35, 88.74, 92.22, 90.72], PALETTE.steel, 84, 96);
  renderSparkline("spark-fair", [88.7, 89.4, 90.3, 90.7, 91.4, 92.2], PALETTE.teal, 85, 95);

  const domChart = getOrInitChart("analytics-domain-chart");
  if (domChart) {
    domChart.setOption({
      tooltip: {
        trigger: "axis",
        confine: true,
        backgroundColor: "rgba(10,12,18,0.96)",
        borderColor: PALETTE.crimsonBright,
        textStyle: { color: "#fff", fontSize: 12 },
        formatter: (p) => {
          const d = A.domain_importance[p[0].dataIndex];
          return `<strong>${d.domain}</strong> (${d.n_features} features)<br/>Out-of-Sample ΔRMSLE: <strong>+${d.delta_rmsle.toFixed(4)}</strong><br/>Out-of-Sample ΔRMSE: <strong>+£${d.delta_rmse_gbp.toFixed(1)}</strong><br/>Native Gain Share: ${d.native_gain_pct}%`;
        },
      },
      grid: { left: 16, right: 102, top: 10, bottom: 24, containLabel: true },
      xAxis: {
        type: "value",
        axisLabel: { color: "#94a3b8", fontFamily: "JetBrains Mono", fontSize: 11 },
        splitLine: { lineStyle: { color: "rgba(255,255,255,0.06)" } },
      },
      yAxis: {
        type: "category",
        inverse: true,
        data: A.domain_importance.map((d) => d.domain),
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: "#e2e8f0", fontSize: 11, fontWeight: 600 },
      },
      series: [
        {
          type: "bar",
          barWidth: 20,
          data: A.domain_importance.map((d) => ({
            value: d.delta_rmsle,
            itemStyle: {
              borderRadius: [0, 6, 6, 0],
              color: DOMAIN_COLORS[d.domain] || PALETTE.steel,
            },
          })),
          label: {
            show: true,
            position: "right",
            color: "#cbd5e1",
            fontFamily: "JetBrains Mono",
            fontSize: 10.5,
            formatter: (p) => {
              const d = A.domain_importance[p.dataIndex];
              return `+${d.delta_rmsle.toFixed(4)} (+£${d.delta_rmse_gbp})`;
            },
          },
        },
      ],
    });
  }

  const covChart = getOrInitChart("analytics-conformal-chart");
  if (covChart) {
    covChart.setOption({
      tooltip: {
        trigger: "axis",
        confine: true,
        backgroundColor: "rgba(10,12,18,0.96)",
        borderColor: PALETTE.steel,
        textStyle: { color: "#fff", fontSize: 12 },
      },
      legend: { top: 0, textStyle: { color: "#cbd5e1", fontSize: 11 } },
      grid: { left: 46, right: 52, top: 34, bottom: 32 },
      xAxis: {
        type: "category",
        data: A.conformal_tiers.map((t) => t.tier),
        axisLabel: { color: "#cbd5e1", fontSize: 10.5 },
        axisLine: { lineStyle: { color: "rgba(255,255,255,0.12)" } },
      },
      yAxis: {
        type: "value",
        min: 60,
        max: 100,
        axisLabel: { color: "#94a3b8", formatter: "{value}%", fontFamily: "JetBrains Mono", fontSize: 11 },
        splitLine: { lineStyle: { color: "rgba(255,255,255,0.06)" } },
      },
      series: [
        {
          name: "80% Conformal PI",
          type: "bar",
          barWidth: 24,
          data: A.conformal_tiers.map((t) => t.cov80_pct),
          itemStyle: { color: PALETTE.steel, borderRadius: [5, 5, 0, 0] },
          markLine: {
            silent: true,
            symbol: "none",
            label: { formatter: "{c}%", color: PALETTE.steel, fontFamily: "JetBrains Mono", fontSize: 10.5 },
            lineStyle: { color: PALETTE.steel, type: "dashed", width: 1.3 },
            data: [{ yAxis: 80 }],
          },
        },
        {
          name: "90% Conformal PI",
          type: "bar",
          barWidth: 24,
          data: A.conformal_tiers.map((t) => t.cov90_pct),
          itemStyle: { color: PALETTE.teal, borderRadius: [5, 5, 0, 0] },
          markLine: {
            silent: true,
            symbol: "none",
            label: { formatter: "{c}%", color: PALETTE.crimsonText, fontFamily: "JetBrains Mono", fontSize: 10.5 },
            lineStyle: { color: PALETTE.crimsonText, type: "dashed", width: 1.5 },
            data: [{ yAxis: 90 }],
          },
        },
      ],
    });
  }

  // Top-10 Individual Predictors — Color-Synced to each feature's 7-Domain color
  const maxPred = A.top_predictors[0].delta_rmsle;
  document.getElementById("top10-predictors-grid").innerHTML = A.top_predictors
    .map((p) => {
      const pct = Math.max(10, (p.delta_rmsle / maxPred) * 100);
      const domColor = DOMAIN_COLORS[p.domain] || PALETTE.steel;
      return `
        <div class="predictor-tile">
          <div class="pred-rank mono">
            <span class="pred-dot" style="background:${domColor};"></span>
            <span>#${p.rank} · ${p.domain}</span>
          </div>
          <div class="pred-name mono">${p.feature}</div>
          <div class="pred-val mono" style="color:${domColor};">+${p.delta_rmsle.toFixed(4)}</div>
          <div class="rank-bar-track">
            <div class="rank-bar-fill" style="width:${pct.toFixed(0)}%; background:${domColor};"></div>
          </div>
        </div>
      `;
    })
    .join("");

  document.getElementById("leaderboard-tbody").innerHTML = A.sealed_test_leaderboard
    .map((r) => {
      const gapVal = r.test_rmse - r.cv_rmse;
      const badgeCls = r.rank === 1 ? "crimson" : r.status.includes("MEMBER") ? "teal" : "ochre";
      return `
        <tr>
          <td class="mono"><strong>#${r.rank}</strong></td>
          <td><strong>${r.model}</strong></td>
          <td class="muted">${r.family}</td>
          <td class="num mono">£${r.cv_rmse.toFixed(2)}</td>
          <td class="num mono"><strong class="${r.rank === 1 ? "crimson-text" : ""}">£${r.test_rmse.toFixed(2)}</strong></td>
          <td class="num mono teal-text">${formatSignedGBP(gapVal, 2)}</td>
          <td><span class="delta-badge ${badgeCls} mono">${r.status}</span></td>
        </tr>
      `;
    })
    .join("");

  document.getElementById("borough-search").addEventListener("input", renderBoroughAuditTable);
  document.querySelectorAll("#borough-audit-table th[data-sort]").forEach((th) => {
    th.addEventListener("click", () => {
      const col = th.dataset.sort;
      if (STATE.sortCol === col) {
        STATE.sortAsc = !STATE.sortAsc;
      } else {
        STATE.sortCol = col;
        STATE.sortAsc = col === "borough" || col === "price_rank" || col === "dist_center_km";
      }
      renderBoroughAuditTable();
    });
  });

  renderBoroughAuditTable();
}

function renderSparkline(id, values, color, fixedMin = null, fixedMax = null) {
  const chart = getOrInitChart(id);
  if (!chart) return;
  chart.setOption({
    grid: { left: 2, right: 2, top: 6, bottom: 2 },
    xAxis: { type: "category", show: false, data: values.map((_, i) => i) },
    yAxis: {
      type: "value",
      show: false,
      min: fixedMin != null ? fixedMin : (v) => v.min * 0.92,
      max: fixedMax != null ? fixedMax : (v) => v.max * 1.04,
    },
    series: [
      {
        type: "line",
        smooth: true,
        symbol: "none",
        data: values,
        lineStyle: { color, width: 2.2 },
        areaStyle: {
          color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
            { offset: 0, color: `${color}44` },
            { offset: 1, color: `${color}02` },
          ]),
        },
      },
    ],
  });
}

function renderBoroughAuditTable() {
  const query = document.getElementById("borough-search").value.trim().toLowerCase();
  const rows = STATE.analytics.boroughs
    .filter((b) => b.borough.toLowerCase().includes(query))
    .sort((a, b) => {
      const va = a[STATE.sortCol];
      const vb = b[STATE.sortCol];
      if (typeof va === "string") return STATE.sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
      return STATE.sortAsc ? (va || 0) - (vb || 0) : (vb || 0) - (va || 0);
    });

  const tbody = document.getElementById("borough-audit-tbody");
  tbody.innerHTML = rows
    .map(
      (b) => `
      <tr data-borough="${b.borough}">
        <td class="mono muted">#${b.price_rank}</td>
        <td><strong>${b.borough}</strong></td>
        <td class="num mono steel-text">£${Math.round(b.bench_private_gbp)}</td>
        <td class="num mono crimson-text"><strong>£${Math.round(b.bench_1bed_gbp)}</strong></td>
        <td class="num mono teal-text">£${Math.round(b.bench_luxury_gbp)}</td>
        <td class="num mono">${b.n_train_listings.toLocaleString()}</td>
        <td class="num mono ochre-text">${b.crime_metric ? Math.round(b.crime_metric).toLocaleString() : "N/A"}</td>
        <td class="num mono muted">${b.pop_metric ? Math.round(b.pop_metric).toLocaleString() : "N/A"}</td>
        <td class="num mono muted">${b.dist_center_km.toFixed(1)} km</td>
      </tr>
    `
    )
    .join("");

  tbody.querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", () => {
      switchTab("map");
      setTimeout(() => selectBorough(tr.dataset.borough, true), 120);
    });
  });
}