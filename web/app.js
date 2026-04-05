/* ═══════════════════════════════════════════════
   PRISM — App Logic (Dark Red/Amber Theme)
   ═══════════════════════════════════════════════ */

const API = "";

const C = {
    red:     "#E53935",
    orange:  "#FF6B35",
    amber:   "#FF8F00",
    warmOr:  "#FFA726",
    deep:    "#BF360C",
    coral:   "#FF7043",
    crimson: "#D32F2F",
    gold:    "#FFB300",
    rust:    "#A1410A",
    cherry:  "#C62828",
    rAlpha:  "rgba(229, 57, 53, 0.35)",
    oAlpha:  "rgba(255, 107, 53, 0.35)",
    aAlpha:  "rgba(255, 143, 0, 0.35)",
    gridLine: "rgba(255, 255, 255, 0.05)",
    tick:     "#9c8a81",
};

const CHART_BASE = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
        legend: { labels: { color: "#c7b5ac", font: { family: "Inter", size: 10 }, usePointStyle: true, pointStyleWidth: 8, padding: 14 } },
        tooltip: {
            backgroundColor: "rgba(18, 12, 10, 0.95)", borderColor: "rgba(229,57,53,0.15)", borderWidth: 1,
            titleFont: { family: "Inter", weight: "600", size: 12 },
            bodyFont: { family: "Inter", size: 11 }, cornerRadius: 8, padding: 10,
            titleColor: "#fdfbf9", bodyColor: "#c7b5ac",
        },
    },
    scales: {
        x: { ticks: { color: C.tick, font: { family: "Inter", size: 9 } }, grid: { color: C.gridLine }, border: { color: 'transparent' } },
        y: { ticks: { color: C.tick, font: { family: "Inter", size: 9 } }, grid: { color: C.gridLine }, border: { color: 'transparent' } },
    },
};

let charts = {};

// ═══════ NAV ═══════
document.querySelectorAll(".sidebar-link").forEach(link => {
    link.addEventListener("click", e => {
        e.preventDefault();
        const sec = link.dataset.section;
        document.querySelectorAll(".sidebar-link").forEach(l => l.classList.remove("active"));
        link.classList.add("active");
        document.querySelectorAll(".section").forEach(s => s.classList.remove("active"));
        document.getElementById(sec).classList.add("active");
    });
});

async function fetchJSON(ep) {
    try { const r = await fetch(`${API}${ep}`); return r.ok ? await r.json() : null; }
    catch { return null; }
}

// ═══════ DASHBOARD ═══════
async function loadDashboard() {
    const ov = await fetchJSON("/api/overview");
    if (!ov) return;

    // KPIs
    const etNames = Object.keys(ov.enterotype_counts);
    const topEt = etNames.length ? etNames.reduce((a, b) => ov.enterotype_counts[a] > ov.enterotype_counts[b] ? a : b) : "N/A";
    document.getElementById("kpiEnterotype").textContent = topEt.replace("Enterotype_", "");

    const riskPct = ov.risk_pct;
    const riskScore = Math.round(100 - riskPct * 1.5);
    document.getElementById("kpiRiskScore").textContent = riskScore;
    const riskLevel = riskScore > 70 ? "Low" : riskScore > 40 ? "Moderate" : "High";
    const riskBadge = document.getElementById("kpiRiskBadge");
    riskBadge.textContent = riskLevel;
    riskBadge.style.background = riskLevel === "Low" ? "rgba(76,175,80,0.15)" : riskLevel === "Moderate" ? C.aAlpha : C.rAlpha;
    riskBadge.style.color = riskLevel === "Low" ? "#4CAF50" : riskLevel === "Moderate" ? C.amber : C.red;
    document.getElementById("kpiRiskCompare").textContent = `${ov.risk_count} at-risk of ${ov.total_samples}`;

    document.getElementById("kpiShannon").textContent = ov.shannon_mean;
    document.getElementById("kpiShannonCompare").textContent = `Shannon Index (SD: ${ov.shannon_std})`;
    document.getElementById("kpiFB").textContent = ov.fb_ratio_mean;

    // Genus bar
    const comp = await fetchJSON("/api/composition");
    if (comp) {
        if (charts.genusBar) charts.genusBar.destroy();
        const gradient = comp.genera.slice(0, 12).map((_, i) => {
            const t = i / 12;
            return `rgba(${229 + Math.round(t * 26)}, ${57 + Math.round(t * 86)}, ${53 + Math.round(t * -18)}, 0.7)`;
        });
        charts.genusBar = new Chart(document.getElementById("genusBar"), {
            type: "bar",
            data: {
                labels: comp.genera.slice(0, 12),
                datasets: [{ data: comp.mean_abundances.slice(0, 12), backgroundColor: gradient, borderRadius: 3, borderSkipped: false }],
            },
            options: { ...CHART_BASE, indexAxis: "y", plugins: { ...CHART_BASE.plugins, legend: { display: false } },
                scales: {
                    x: { ...CHART_BASE.scales.x },
                    y: { ...CHART_BASE.scales.y, ticks: { ...CHART_BASE.scales.y.ticks, font: { family: "JetBrains Mono", size: 9 } } },
                },
            },
        });
    }

    // PCoA mini
    const pcoa = await fetchJSON("/api/pcoa");
    if (pcoa && pcoa.x.length) renderPCoA("pcoaScatter", pcoa, false);

    // Enterotype scatter mini
    const etData = await fetchJSON("/api/enterotypes");
    if (etData && etData.embedding_x) renderEnterotypeScatter("enterotypeScatter", etData, false);

    // Risk gauge
    renderRiskGauge(riskScore);

    // SHAP mini
    const shap = await fetchJSON("/api/shap");
    if (shap) {
        const list = document.getElementById("shapMiniList");
        list.innerHTML = shap.features.slice(0, 5).map((f, i) => {
            const maxVal = shap.importance[0];
            const pct = Math.round((shap.importance[i] / maxVal) * 100);
            const sign = shap.importance[i] > 0 ? "+" : "";
            return `<div class="shap-item">
                <span class="s-name">${f}</span>
                <div class="s-bar" style="width:${pct}%"></div>
                <span class="s-val">${sign}${shap.importance[i].toFixed(2)}</span>
            </div>`;
        }).join("");
    }

    // Quick advisory
    const advData = await fetchJSON("/api/samples?page=1&per_page=1");
    if (advData && advData.samples.length) {
        const sampleId = advData.samples[0].id;
        const adv = await fetchJSON(`/api/advisory/${sampleId}`);
        if (adv) renderQuickAdvisory(adv);
    }

    // Cohort donut
    renderCohortDonut();
}

function renderRiskGauge(score) {
    if (charts.riskGauge) charts.riskGauge.destroy();
    const color = score > 70 ? "#4CAF50" : score > 40 ? C.amber : C.red;
    charts.riskGauge = new Chart(document.getElementById("riskGauge"), {
        type: "doughnut",
        data: {
            datasets: [{
                data: [score, 100 - score],
                backgroundColor: [color, "rgba(255,255,255,0.03)"],
                borderWidth: 0,
            }],
        },
        options: {
            responsive: true, maintainAspectRatio: false,
            cutout: "75%", rotation: -90, circumference: 180,
            plugins: { legend: { display: false }, tooltip: { enabled: false } },
        },
    });
    document.getElementById("gaugeVal").textContent = score;
}

function renderQuickAdvisory(adv) {
    const sections = [
        { key: "dietary", title: "DIET", icon: "🥬", desc: "" },
        { key: "probiotic", title: "PROBIOTICS", icon: "💊", desc: "" },
        { key: "lifestyle", title: "LIFESTYLE", icon: "🏃", desc: "" },
    ];
    const a = adv.advisory;
    sections.forEach(s => {
        const recs = a[s.key] || [];
        if (recs.length) { s.desc = recs[0].recommendation; s.priority = recs[0].priority; }
    });

    document.getElementById("advQuickGrid").innerHTML = sections.map(s =>
        `<div class="adv-quick-card">
            <div class="aqc-icon">${s.icon}</div>
            <div class="aqc-body">
                <div class="aqc-title">${s.title}</div>
                <div class="aqc-desc">${s.desc || 'No recommendations'}</div>
            </div>
            ${s.priority ? `<span class="aqc-badge ${s.priority === 'High' ? 'high' : 'medium'}">${s.priority} Impact</span>` : ''}
        </div>`
    ).join("");
}

async function renderCohortDonut() {
    // Use hardcoded body site distribution since we know construction
    const sites = { Stool: 847, Buccal_mucosa: 350, Tongue_dorsum: 350, Supragingival_plaque: 300, Anterior_nares: 300, Posterior_fornix: 250 };
    const labels = Object.keys(sites).map(s => s.replace("_", " "));
    const values = Object.values(sites);
    const colors = [C.red, C.orange, C.amber, C.warmOr, C.coral, C.gold];

    if (charts.cohortDonut) charts.cohortDonut.destroy();
    charts.cohortDonut = new Chart(document.getElementById("cohortDonut"), {
        type: "doughnut",
        data: {
            labels,
            datasets: [{ data: values, backgroundColor: colors, borderColor: "#110b0a", borderWidth: 2, hoverOffset: 6 }],
        },
        options: {
            responsive: true, maintainAspectRatio: false, cutout: "60%",
            plugins: {
                legend: { position: "right", labels: { color: "#c7b5ac", font: { family: "Inter", size: 9 }, padding: 8, usePointStyle: true, pointStyleWidth: 6 } },
                tooltip: CHART_BASE.plugins.tooltip,
            },
        },
    });
}

// ═══════ SHARED CHART HELPERS ═══════
const ETYPE_COLORS = {
    Enterotype_Bacteroides: C.red,
    Enterotype_Faecalibacterium: C.orange,
    Enterotype_Prevotella: C.amber,
    Enterotype_Ruminococcus: C.gold,
};

function renderPCoA(canvasId, pcoa, showTitle = true) {
    const unique = [...new Set(pcoa.enterotypes)];
    const datasets = unique.map(et => {
        const color = ETYPE_COLORS[et] || C.coral;
        const idx = pcoa.enterotypes.map((e, i) => e === et ? i : -1).filter(i => i >= 0);
        return {
            label: et.replace("Enterotype_", ""),
            data: idx.map(i => ({ x: pcoa.x[i], y: pcoa.y[i] })),
            backgroundColor: color + "50",
            borderColor: color, borderWidth: 1,
            pointRadius: 2.5, pointHoverRadius: 5,
        };
    });
    if (charts[canvasId]) charts[canvasId].destroy();
    charts[canvasId] = new Chart(document.getElementById(canvasId), {
        type: "scatter", data: { datasets },
        options: {
            ...CHART_BASE,
            plugins: { ...CHART_BASE.plugins, legend: { position: "top", ...CHART_BASE.plugins.legend } },
            scales: {
                x: { ...CHART_BASE.scales.x, title: showTitle ? { display: true, text: "PCoA 1", color: C.tick, font: { size: 10 } } : { display: false } },
                y: { ...CHART_BASE.scales.y, title: showTitle ? { display: true, text: "PCoA 2", color: C.tick, font: { size: 10 } } : { display: false } },
            },
        },
    });
}

function renderEnterotypeScatter(canvasId, data, showTitle = true) {
    const unique = [...new Set(data.labels)];
    const datasets = unique.map(et => {
        const color = ETYPE_COLORS[et] || C.coral;
        const idx = data.labels.map((e, i) => e === et ? i : -1).filter(i => i >= 0);
        return {
            label: et.replace("Enterotype_", ""),
            data: idx.map(i => ({ x: data.embedding_x[i], y: data.embedding_y[i] })),
            backgroundColor: color + "45",
            borderColor: color, borderWidth: 1,
            pointRadius: 3, pointHoverRadius: 6,
        };
    });
    if (charts[canvasId]) charts[canvasId].destroy();
    charts[canvasId] = new Chart(document.getElementById(canvasId), {
        type: "scatter", data: { datasets },
        options: {
            ...CHART_BASE,
            plugins: { ...CHART_BASE.plugins, legend: { position: "top", ...CHART_BASE.plugins.legend } },
            scales: {
                x: { ...CHART_BASE.scales.x, title: showTitle ? { display: true, text: `${data.embedding_method || "MDS"} 1`, color: C.tick } : { display: false } },
                y: { ...CHART_BASE.scales.y, title: showTitle ? { display: true, text: `${data.embedding_method || "MDS"} 2`, color: C.tick } : { display: false } },
            },
        },
    });
}

// ═══════ DIVERSITY PAGE ═══════
async function loadDiversity() {
    const data = await fetchJSON("/api/diversity");
    if (!data) return;
    document.getElementById("divShannonMean").textContent = data.shannon.mean;
    document.getElementById("divChao1Mean").textContent = data.chao1.mean;
    document.getElementById("divFBMean").textContent = data.fb_ratio.mean;
    document.getElementById("divFBElevated").textContent = data.fb_ratio.elevated_count;

    // Shannon histogram
    const sBins = histogram(data.shannon.values, 25);
    if (charts.shannonHist) charts.shannonHist.destroy();
    charts.shannonHist = new Chart(document.getElementById("shannonHist"), {
        type: "bar",
        data: {
            labels: sBins.labels,
            datasets: [{ data: sBins.counts, backgroundColor: sBins.counts.map((_, i) => i / sBins.counts.length < 0.25 ? C.rAlpha : C.oAlpha),
                borderColor: sBins.counts.map((_, i) => i / sBins.counts.length < 0.25 ? C.red : C.orange), borderWidth: 1, borderRadius: 2 }],
        },
        options: { ...CHART_BASE, plugins: { ...CHART_BASE.plugins, legend: { display: false } },
            scales: { x: { ...CHART_BASE.scales.x, title: { display: true, text: "Shannon H'", color: C.tick, font: { size: 10 } } },
                      y: { ...CHART_BASE.scales.y, title: { display: true, text: "Count", color: C.tick, font: { size: 10 } } } } },
    });

    // F/B hist
    const fBins = histogram(data.fb_ratio.values.filter(v => v < 20), 25);
    if (charts.fbHist) charts.fbHist.destroy();
    charts.fbHist = new Chart(document.getElementById("fbHist"), {
        type: "bar",
        data: {
            labels: fBins.labels,
            datasets: [{ data: fBins.counts,
                backgroundColor: fBins.counts.map((_, i) => parseFloat(fBins.labels[i]) > 3 ? C.rAlpha : C.aAlpha),
                borderColor: fBins.counts.map((_, i) => parseFloat(fBins.labels[i]) > 3 ? C.red : C.amber), borderWidth: 1, borderRadius: 2 }],
        },
        options: { ...CHART_BASE, plugins: { ...CHART_BASE.plugins, legend: { display: false } },
            scales: { x: { ...CHART_BASE.scales.x, title: { display: true, text: "F/B Ratio", color: C.tick, font: { size: 10 } } },
                      y: { ...CHART_BASE.scales.y, title: { display: true, text: "Count", color: C.tick, font: { size: 10 } } } } },
    });

    // PCoA full
    const pcoa = await fetchJSON("/api/pcoa");
    if (pcoa && pcoa.x.length) renderPCoA("pcoaFull", pcoa, true);
}

// ═══════ ENTEROTYPES PAGE ═══════
async function loadEnterotypes() {
    const data = await fetchJSON("/api/enterotypes");
    if (!data) return;

    const ETYPE_DESC = {
        Enterotype_Bacteroides: "Associated with high animal protein and saturated fat consumption",
        Enterotype_Faecalibacterium: "Associated with mixed dietary patterns and fiber fermentation",
        Enterotype_Prevotella: "Associated with high dietary fiber and carbohydrate intake",
    };
    const colorArr = [C.red, C.orange, C.amber];
    const sorted = Object.entries(data.counts).sort((a, b) => b[1] - a[1]);
    document.getElementById("etypeCards").innerHTML = sorted.map(([name, count], i) =>
        `<div class="etype-card">
            <div class="etype-name" style="color:${colorArr[i % 3]}">${name.replace("Enterotype_", "")}-dominant</div>
            <div class="etype-count">${count}</div>
            <div class="etype-label">samples</div>
            <div class="etype-desc">${ETYPE_DESC[name] || "Community profile"}</div>
        </div>`
    ).join("");

    if (data.embedding_x) {
        document.getElementById("embedMethod").textContent = data.embedding_method || "MDS";
        renderEnterotypeScatter("etypeFullScatter", data, true);
    }
}

// ═══════ CLASSIFICATION PAGE ═══════
async function loadClassification() {
    const shap = await fetchJSON("/api/shap");
    if (!shap) return;
    if (charts.shapBar) charts.shapBar.destroy();
    const colors = shap.features.map((_, i) => {
        const palette = [C.red, C.orange, C.amber, C.warmOr, C.coral, C.gold, C.deep, C.crimson, C.rust, C.cherry];
        return palette[i % palette.length] + "60";
    });
    const borders = shap.features.map((_, i) => {
        const palette = [C.red, C.orange, C.amber, C.warmOr, C.coral, C.gold, C.deep, C.crimson, C.rust, C.cherry];
        return palette[i % palette.length];
    });
    charts.shapBar = new Chart(document.getElementById("shapBar"), {
        type: "bar",
        data: { labels: shap.features, datasets: [{ data: shap.importance, backgroundColor: colors, borderColor: borders, borderWidth: 1, borderRadius: 3, borderSkipped: false }] },
        options: { ...CHART_BASE, indexAxis: "y", plugins: { ...CHART_BASE.plugins, legend: { display: false } },
            scales: { x: { ...CHART_BASE.scales.x, title: { display: true, text: "Mean |SHAP value|", color: C.tick, font: { size: 10 } } },
                      y: { ...CHART_BASE.scales.y, ticks: { ...CHART_BASE.scales.y.ticks, font: { family: "JetBrains Mono", size: 9 } } } } },
    });
}

// ═══════ ADVISORY ═══════
async function loadSampleList() {
    const data = await fetchJSON("/api/samples?page=1&per_page=100");
    if (!data) return;
    document.getElementById("sampleSelect").innerHTML = data.samples.map(s =>
        `<option value="${s.id}">${s.id} | Shannon: ${s.shannon} | ${s.enterotype.replace("Enterotype_", "")} | ${s.risk ? "AT RISK" : "Normal"}</option>`
    ).join("");
}

async function loadAdvisory() {
    const sid = document.getElementById("sampleSelect").value;
    if (!sid) return;
    const btn = document.getElementById("generateBtn");
    btn.textContent = "Generating..."; btn.disabled = true;
    const data = await fetchJSON(`/api/advisory/${sid}`);
    btn.textContent = "Generate Advisory"; btn.disabled = false;
    if (!data) { document.getElementById("advisoryContent").innerHTML = `<div class="adv-placeholder"><p>Failed.</p></div>`; return; }

    const p = data.profile, a = data.advisory;
    const riskColor = a.summary.overall_risk === "High" ? C.red : a.summary.overall_risk === "Moderate" ? C.amber : "#4CAF50";

    let html = `<div class="adv-profile">
        <div class="adv-stat"><div class="adv-stat-value" style="color:${riskColor}">${a.summary.overall_risk}</div><div class="adv-stat-label">Risk Level</div></div>
        <div class="adv-stat"><div class="adv-stat-value" style="color:${C.orange}">${p.shannon_index.toFixed(2)}</div><div class="adv-stat-label">Shannon Index</div></div>
        <div class="adv-stat"><div class="adv-stat-value" style="color:${C.amber}">${p.fb_ratio.toFixed(2)}</div><div class="adv-stat-label">F/B Ratio</div></div>
        <div class="adv-stat"><div class="adv-stat-value" style="color:${C.warmOr}">${p.enterotype_name.replace("Enterotype_", "")}</div><div class="adv-stat-label">Enterotype</div></div>
    </div>`;

    const secs = [
        { key: "dietary", title: "Dietary Recommendations" },
        { key: "probiotic", title: "Probiotic Recommendations" },
        { key: "lifestyle", title: "Lifestyle Recommendations" },
        { key: "medical_flags", title: "Medical Flags" },
    ];
    for (const sec of secs) {
        const recs = a[sec.key]; if (!recs || !recs.length) continue;
        html += `<div class="adv-section"><div class="adv-section-title">${sec.title}</div>`;
        for (const r of recs) {
            html += `<div class="adv-rec ${r.priority === 'High' || r.priority === 'Critical' ? 'high' : ''}">
                <div class="adv-rec-header"><span class="adv-priority ${r.priority}">${r.priority}</span><span class="adv-rec-title">${r.recommendation}</span></div>
                <div class="adv-rec-details">${r.details}</div>
                <div class="adv-rec-evidence">Evidence: ${r.evidence}</div></div>`;
        }
        html += `</div>`;
    }
    html += `<div class="adv-disclaimer"><strong>DISCLAIMER:</strong> This advisory is generated based on microbiome science literature and is intended as health guidance only. It does NOT constitute medical advice. Consult a healthcare professional.</div>`;
    document.getElementById("advisoryContent").innerHTML = html;
}

// ═══════ UTILS ═══════
function histogram(values, bins) {
    const min = Math.min(...values), max = Math.max(...values), w = (max - min) / bins;
    const counts = new Array(bins).fill(0), labels = [];
    for (let i = 0; i < bins; i++) labels.push((min + i * w).toFixed(2));
    for (const v of values) { let idx = Math.floor((v - min) / w); if (idx >= bins) idx = bins - 1; if (idx < 0) idx = 0; counts[idx]++; }
    return { labels, counts };
}

// ═══════ INIT ═══════
async function init() {
    await Promise.all([loadDashboard(), loadSampleList()]);
    const loaded = { dashboard: true };
    document.querySelectorAll(".sidebar-link").forEach(link => {
        link.addEventListener("click", async () => {
            const sec = link.dataset.section;
            if (!loaded[sec]) {
                loaded[sec] = true;
                if (sec === "diversity") await loadDiversity();
                if (sec === "enterotypes") await loadEnterotypes();
                if (sec === "classification") await loadClassification();
            }
        });
    });
}
document.addEventListener("DOMContentLoaded", init);
