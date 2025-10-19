
async function api(path, method="GET", body=null) {
  const opts = { method, headers: { "Content-Type": "application/json" } };
  if (body) opts.body = JSON.stringify(body);
  const res = await fetch(path, opts);
  if (!res.ok) throw new Error(await res.text());
  return await res.json();
}

const statusOut = document.getElementById("statusOut");
const predOut = document.getElementById("predOut");
const selSubject = document.getElementById("selSubject");
const btnStatus = document.getElementById("btnStatus");
const btnLoadSubjects = document.getElementById("btnLoadSubjects");
const btnPredict = document.getElementById("btnPredict");
const chartCanvas = document.getElementById("chart");

btnStatus.onclick = async () => {
  const j = await api("/status");
  statusOut.textContent = JSON.stringify(j, null, 2);
};

btnLoadSubjects.onclick = async () => {
  const j = await api("/subjects");
  selSubject.innerHTML = "";
  j.subjects.forEach(s => {
    const o = document.createElement("option");
    o.value = s; o.textContent = s;
    selSubject.appendChild(o);
  });
};

btnPredict.onclick = async () => {
  const sid = selSubject.value;
  if (!sid) { alert("Selecciona un sujeto"); return; }
  const j = await api("/predict", "POST", { subject_id: sid });
  predOut.textContent = JSON.stringify(j, null, 2);
  drawBars(j.summary);
};

function drawBars(summary) {
  const ctx = chartCanvas.getContext("2d");
  ctx.clearRect(0,0,chartCanvas.width, chartCanvas.height);
  const labels = Object.keys(summary);
  const values = labels.map(k => summary[k]);
  const W = chartCanvas.width, H = chartCanvas.height;
  const pad = 40;
  const bw = (W - 2*pad) / labels.length;
  const maxv = Math.max(...values) || 1;
  ctx.fillStyle = "#58a6ff";
  values.forEach((v, i) => {
    const h = (H - 2*pad) * (v / maxv);
    const x = pad + i*bw + 6;
    const y = H - pad - h;
    ctx.fillRect(x, y, bw-12, h);
    ctx.fillStyle = "#e6edf3";
    ctx.fillText(labels[i], x, H - pad + 14);
    ctx.fillText(v, x, y - 4);
    ctx.fillStyle = "#58a6ff";
  });
}

// auto-load on startup
btnStatus.click();
btnLoadSubjects.click();
