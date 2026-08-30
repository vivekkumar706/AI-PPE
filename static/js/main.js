const video = document.getElementById('video');
const canvas = document.getElementById('captureCanvas');
const annotatedImg = document.getElementById('annotated');
const statusBadge = document.getElementById('statusBadge');
const statusText = document.getElementById('statusText');

const tallyTotal = document.getElementById('tallyTotal');
const tallyCompliant = document.getElementById('tallyCompliant');
const tallyViolation = document.getElementById('tallyViolation');
const peopleList = document.getElementById('peopleList');
const eventLog = document.getElementById('eventLog');

const DETECT_INTERVAL_MS = 700;
let lastComplianceById = {}; // very light dedupe for the event log
let busy = false;

function setStatus(mode, text) {
  statusText.textContent = text;
  statusBadge.classList.toggle('live', mode === 'live');
}

async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    video.srcObject = stream;
    setStatus('live', 'Live');
    requestAnimationFrame(loop);
  } catch (err) {
    setStatus('error', 'Camera unavailable');
    peopleList.innerHTML = `<div class="empty-state">Could not access the camera: ${err.message}. Check browser permissions.</div>`;
  }
}

function captureFrameAsBase64() {
  const w = video.videoWidth;
  const h = video.videoHeight;
  if (!w || !h) return null;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(video, 0, 0, w, h);
  return canvas.toDataURL('image/jpeg', 0.8);
}

function renderPeople(people) {
  if (!people.length) {
    peopleList.innerHTML = '<div class="empty-state">No one in frame yet.</div>';
    return;
  }
  peopleList.innerHTML = people.map((p, i) => `
    <div class="person-row">
      <span>Person ${i + 1}
        <span class="tag ${p.helmet ? 'on' : 'off'}">HELMET</span>
        <span class="tag ${p.vest ? 'on' : 'off'}">VEST</span>
        <span class="tag ${p.mask ? 'on' : 'off'}">MASK</span>
      </span>
      <span class="pill ${p.compliant ? 'compliant' : 'violation'}">${p.compliant ? 'OK' : 'FLAG'}</span>
    </div>
  `).join('');
}

function logEvent(text, cls) {
  const el = document.createElement('div');
  el.className = `event ${cls || ''}`;
  const t = new Date().toLocaleTimeString();
  el.textContent = `[${t}] ${text}`;
  eventLog.appendChild(el);
  while (eventLog.children.length > 40) {
    eventLog.removeChild(eventLog.firstChild);
  }
}

function updateEventLog(people) {
  people.forEach((p, i) => {
    const key = `p${i}`;
    const prev = lastComplianceById[key];
    if (prev === undefined || prev !== p.compliant) {
      logEvent(
        `Person ${i + 1}: ${p.compliant ? 'compliant' : 'PPE violation detected'}`,
        p.compliant ? 'compliant' : 'violation'
      );
    }
    lastComplianceById[key] = p.compliant;
  });
}

async function detectOnce() {
  const dataUrl = captureFrameAsBase64();
  if (!dataUrl) return;

  const res = await fetch('/api/detect', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image: dataUrl }),
  });

  if (!res.ok) {
    setStatus('error', 'Detection error');
    return;
  }

  const data = await res.json();

  annotatedImg.src = data.annotated_image;
  annotatedImg.hidden = false;
  video.style.display = 'none';

  tallyTotal.textContent = data.total;
  tallyCompliant.textContent = data.compliant_count;
  tallyViolation.textContent = data.violation_count;

  renderPeople(data.people);
  updateEventLog(data.people);

  setStatus('live', `Live · ${data.latency_ms}ms`);
}

async function loop() {
  if (!busy) {
    busy = true;
    try {
      await detectOnce();
    } catch (e) {
      setStatus('error', 'Detection error');
    }
    busy = false;
  }
  setTimeout(loop, DETECT_INTERVAL_MS);
}

startCamera();
