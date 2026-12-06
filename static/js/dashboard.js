// Wave bar animation
const w = document.getElementById('wave');
if (w) {
  for (let i = 0; i < 24; i++) {
    const b = document.createElement('i');
    b.style.height = (4 + Math.round(Math.random() * 16)) + 'px';
    w.appendChild(b);
  }
}

// System uptime tracker
let s = 0;
setInterval(() => {
  s++;
  const h = String(Math.floor(s / 3600)).padStart(2, '0');
  const m = String(Math.floor((s % 3600) / 60)).padStart(2, '0');
  const sec = String(s % 60).padStart(2, '0');
  const el = document.getElementById('uptime');
  if (el) el.textContent = `${h}:${m}:${sec}`;
}, 1000);

// Browser Web Speech Engine
let lastVoiceSeq = 0;
function playBrowserVoice(text) {
  if (!text || !window.speechSynthesis) return;
  if (window.speechSynthesis.speaking) return;
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.rate = 1.0;
  utterance.pitch = 1.0;
  window.speechSynthesis.speak(utterance);
}

// Proximity Sonar Radar Beeps
let audioCtx = null;
let lastBeepTime = 0;

function playSonarBeep(freq = 880, duration = 0.06) {
  try {
    if (!audioCtx) {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }
    if (audioCtx.state === 'suspended') {
      audioCtx.resume();
    }
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(freq, audioCtx.currentTime);
    gain.gain.setValueAtTime(0.08, audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + duration);
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.start();
    osc.stop(audioCtx.currentTime + duration);
  } catch (e) {}
}

async function sendControl(action) {
  try {
    await fetch('/api/control/' + action, { method: 'POST' });
  } catch (e) {
    console.error('Control error:', e);
  }
}

const testBtn = document.getElementById('testVoiceBtn');
if (testBtn) {
  testBtn.addEventListener('click', async function () {
    this.textContent = 'Playing...';
    playBrowserVoice("NavEye hybrid assistance online on local and remote speakers");
    await sendControl('test_voice');
    setTimeout(() => { this.textContent = 'Test Voice'; }, 1500);
  });
}

// AI Scene Describer Trigger
async function triggerSceneAI() {
  try {
    const res = await fetch('/api/action/describe_scene', { method: 'POST' });
    const data = await res.json();
    playBrowserVoice(data.message);
  } catch (e) {
    console.error('Scene AI error:', e);
  }
}

// Detection History LocalStorage Sync
const LOCAL_STORAGE_KEY = 'naveye_detection_history';

function getLocalHistory() {
  try {
    return JSON.parse(localStorage.getItem(LOCAL_STORAGE_KEY)) || [];
  } catch (e) {
    return [];
  }
}

function saveLocalHistory(items) {
  try {
    localStorage.setItem(LOCAL_STORAGE_KEY, JSON.stringify(items.slice(-100)));
  } catch (e) {}
}

function clearAllHistory() {
  localStorage.removeItem(LOCAL_STORAGE_KEY);
  sendControl('clear_history');
  renderHistory([]);
}

function renderHistory(items) {
  const container = document.getElementById('detection-history-container');
  if (!container) return;

  if (!items || !items.length) {
    container.innerHTML = '<div class="dh-row"><div class="dh-time">--:--:--</div><div class="dh-label" style="color:var(--dim)">No threat history recorded</div></div>';
    return;
  }

  let html = '';
  const sorted = [...items].reverse().slice(0, 35);
  sorted.forEach(item => {
    let riskColor = item.risk_level === 'CRITICAL' ? 'var(--critical)' : (item.risk_level === 'WARNING' ? 'var(--warning)' : 'var(--safe)');
    let distDisplay = (item.distance_cm !== null && item.distance_cm !== undefined) ? (item.distance_cm + ' cm') : '—';
    html += `<div class="dh-row">
      <div class="dh-time">${item.time}</div>
      <div class="dh-label">${item.description || (item.label + ' detected on ' + item.zone.toLowerCase())}</div>
      <span class="dh-badge" style="background:rgba(255,255,255,.08);color:${riskColor}">${item.risk_level}</span>
      <div class="dh-dist">${distDisplay}</div>
    </div>`;
  });
  container.innerHTML = html;
}

renderHistory(getLocalHistory());

// Polling Dashboard Update Loop (600ms)
async function updateDashboard() {
  try {
    const res = await fetch('/status');
    const data = await res.json();

    // Voice Sync
    if (data.voice_seq > lastVoiceSeq) {
      lastVoiceSeq = data.voice_seq;
      if (data.latest_voice_alert) {
        playBrowserVoice(data.latest_voice_alert);
      }
    }

    // Acoustic Sonar Radar
    if (data.distance_cm !== null && data.distance_cm < 80.0) {
      const now = Date.now();
      const interval = Math.max(100, (data.distance_cm / 80.0) * 600);
      if (now - lastBeepTime >= interval) {
        const pitch = data.distance_cm < 25.0 ? 1200 : 750;
        playSonarBeep(pitch, 0.05);
        lastBeepTime = now;
      }
    }

    // History LocalStorage Sync
    if (data.history && data.history.length) {
      const local = getLocalHistory();
      const existingIds = new Set(local.map(h => h.id));
      let added = false;

      data.history.forEach(item => {
        if (!existingIds.has(item.id)) {
          local.push(item);
          existingIds.add(item.id);
          added = true;
        }
      });

      if (added) {
        saveLocalHistory(local);
        renderHistory(local);
      }
    }

    // Telemetry & Hardware Stats
    document.getElementById('fps-stat').textContent = data.fps + ' FPS';
    document.getElementById('cam-fps-badge').textContent = data.fps + ' FPS';
    document.getElementById('active-ids-tag').textContent = data.objects.length + ' ACTIVE IDs';
    document.getElementById('voice-summary-text').textContent = data.summary;
    if (data.cpu_temp) document.getElementById('cpu-temp-val').textContent = data.cpu_temp;
    if (data.ram_usage) document.getElementById('ram-usage-val').textContent = data.ram_usage;

    // Ultrasonic Center Distance Gauge
    if (data.distance_cm !== null) {
      document.getElementById('og-distance-val').textContent = Math.round(data.distance_cm);

      let statusLabel = 'SAFE (>80cm)';
      let statusColor = 'var(--safe)';
      if (data.distance_cm < 25) {
        statusLabel = 'CRITICAL (<25cm)';
        statusColor = 'var(--critical)';
      } else if (data.distance_cm <= 80) {
        statusLabel = 'WARNING (25-80cm)';
        statusColor = 'var(--warning)';
      }

      document.getElementById('og-distance-status').textContent = 'STATUS: ' + statusLabel;
      document.getElementById('og-distance-status').style.color = statusColor;

      const offset = Math.max(0, Math.min(301, 301 - (data.distance_cm / 400) * 301));
      const gaugeBar = document.getElementById('gauge-bar');
      gaugeBar.style.strokeDashoffset = offset;
      gaugeBar.style.stroke = statusColor;
    } else {
      document.getElementById('og-distance-val').textContent = '--';
      document.getElementById('og-distance-status').textContent = 'STATUS: OUT OF RANGE';
      document.getElementById('og-distance-status').style.color = 'var(--dim)';
    }

    // Directional Navigation Guidance HUD
    const action = data.navigation_action || "PROCEED FORWARD";
    document.getElementById('nav-action-title').textContent = action;
    document.getElementById('nav-action-sub').textContent = "Recommended Path: " + data.safe_path + " ZONE";

    let icon = "🡹";
    let actionColor = "var(--safe)";
    if (action.includes("STOP") || action.includes("CAUTION")) {
      icon = "🛑";
      actionColor = "var(--critical)";
    } else if (action.includes("LEFT")) {
      icon = "🡸";
      actionColor = "var(--warning)";
    } else if (action.includes("RIGHT")) {
      icon = "🡺";
      actionColor = "var(--warning)";
    }

    document.getElementById('nav-action-icon').textContent = icon;
    document.getElementById('nav-action-title').style.color = actionColor;

    // Zone Clearance Cards
    if (data.zone_clearance) {
      function getZColor(state) {
        if (state === "BLOCKED") return "var(--critical)";
        if (state === "CAUTION") return "var(--warning)";
        return "var(--safe)";
      }
      const zl = document.getElementById('zstate-left');
      const zc = document.getElementById('zstate-center');
      const zr = document.getElementById('zstate-right');

      zl.textContent = data.zone_clearance.LEFT;
      zl.style.color = getZColor(data.zone_clearance.LEFT);
      zc.textContent = data.zone_clearance.CENTER;
      zc.style.color = getZColor(data.zone_clearance.CENTER);
      zr.textContent = data.zone_clearance.RIGHT;
      zr.style.color = getZColor(data.zone_clearance.RIGHT);
    }

    // Tracked Objects Table
    const tbody = document.getElementById('objects-table-body');
    if (!data.objects.length) {
      tbody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:var(--dim);">No active confirmed tracks</td></tr>';
    } else {
      let rows = '';
      data.objects.forEach(o => {
        let riskColor = o.risk_level === 'CRITICAL' ? 'var(--critical)' : (o.risk_level === 'WARNING' ? 'var(--warning)' : 'var(--safe)');
        rows += `<tr>
          <td><span class="idchip">ID ${o.id}</span></td>
          <td style="font-weight:700;">${o.label}</td>
          <td><span class="zonechip">${o.zone}</span></td>
          <td class="ttc" style="color:var(--text);">${o.distance_cm !== null ? o.distance_cm + ' cm' : '—'}</td>
          <td><span class="behav">${o.behavior}</span></td>
          <td><span class="tag" style="background:rgba(255,255,255,.08);color:${riskColor}">${o.risk_level}</span></td>
          <td style="font-family:'IBM Plex Mono',monospace;color:var(--dim);">${(o.confidence * 100).toFixed(0)}%</td>
        </tr>`;
      });
      tbody.innerHTML = rows;
    }

    // Priority Voice Queue
    const qcontainer = document.getElementById('voice-queue-rows');
    if (!data.objects.length) {
      qcontainer.innerHTML = '<div class="qrow"><div class="qnum">1</div><div class="qtext">No active obstacles</div><div class="qrisk" style="color:var(--safe)">SAFE</div></div>';
    } else {
      let qhtml = '';
      const sorted = [...data.objects].sort((a, b) => b.risk_score - a.risk_score);
      sorted.slice(0, 4).forEach((o, i) => {
        let riskColor = o.risk_level === 'CRITICAL' ? 'var(--critical)' : (o.risk_level === 'WARNING' ? 'var(--warning)' : 'var(--safe)');
        let dStr = o.distance_cm ? `${o.distance_cm}cm` : 'nearby';
        qhtml += `<div class="qrow">
          <div class="qnum">${i + 1}</div>
          <div class="qtext">ID${o.id} ${o.label} — ${o.behavior.toLowerCase()}, ${dStr} on ${o.zone.toLowerCase()}</div>
          <div class="qrisk" style="color:${riskColor}">${o.risk_level}</div>
        </div>`;
      });
      qcontainer.innerHTML = qhtml;
    }

  } catch (err) {
    console.error('Dashboard polling error:', err);
  }
}

setInterval(updateDashboard, 600);
updateDashboard();

// Navigation link active toggling
const navLinks = document.querySelectorAll('.side .nav-item');
const sections = document.querySelectorAll('.dashboard-section');

navLinks.forEach(link => {
  link.addEventListener('click', function () {
    navLinks.forEach(n => n.classList.remove('active'));
    this.classList.add('active');
  });
});

window.addEventListener('scroll', () => {
  let currentSectionId = '';
  sections.forEach(section => {
    const sectionTop = section.offsetTop - 80;
    if (window.scrollY >= sectionTop) {
      currentSectionId = section.getAttribute('id');
    }
  });

  if (currentSectionId) {
    navLinks.forEach(link => {
      link.classList.remove('active');
      if (link.getAttribute('href') === '#' + currentSectionId) {
        link.classList.add('active');
      }
    });
  }
});
