// Shared helpers used by every page.
// The JWT token is stored in the browser after login and sent with every API call.

const API = {
  token() { return localStorage.getItem("token"); },
  user() { try { return JSON.parse(localStorage.getItem("user")); } catch { return null; } },
  save(data) {
    localStorage.setItem("token", data.access_token);
    localStorage.setItem("user", JSON.stringify(data.user));
  },
  logout() {
    localStorage.removeItem("token");
    localStorage.removeItem("user");
    window.location.href = "/";
  },
  async call(method, path, body) {
    const headers = { "Content-Type": "application/json" };
    if (API.token()) headers["Authorization"] = "Bearer " + API.token();
    const res = await fetch(path, { method, headers, body: body ? JSON.stringify(body) : undefined });
    if (res.status === 401) { API.logout(); throw new Error("Please log in again"); }
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      let msg = data.detail || res.statusText;
      if (Array.isArray(msg)) msg = msg.map(e => `${e.loc.slice(-1)[0]}: ${e.msg}`).join("; ");
      throw new Error(msg);
    }
    return data;
  },
  get: (p) => API.call("GET", p),
  post: (p, b) => API.call("POST", p, b || {}),
  put: (p, b) => API.call("PUT", p, b),
  del: (p) => API.call("DELETE", p),

  // Download a CSV (needs the token, so we can't use a plain link)
  async download(path, filename) {
    const res = await fetch(path, { headers: { Authorization: "Bearer " + API.token() } });
    const blob = await res.blob();
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    a.click();
  },
};

// Redirect to the login page if the user is not logged in with the right role
function requireRole(role) {
  const u = API.user();
  if (!API.token() || !u || u.role !== role) { window.location.href = "/"; return null; }
  document.querySelectorAll("[data-username]").forEach(el => el.textContent = u.full_name || u.username);
  return u;
}

function homeFor(role) {
  return { patient: "/patient.html", hospital: "/hospital.html", government: "/government.html" }[role] || "/";
}

function toast(message, type = "success") {
  const box = document.getElementById("toast-box") || (() => {
    const d = document.createElement("div");
    d.id = "toast-box";
    d.className = "toast-container position-fixed bottom-0 end-0 p-3";
    document.body.appendChild(d);
    return d;
  })();
  const el = document.createElement("div");
  el.className = `toast align-items-center text-bg-${type} border-0 show mb-2`;
  el.innerHTML = `<div class="d-flex"><div class="toast-body"></div>
    <button type="button" class="btn-close btn-close-white me-2 m-auto"></button></div>`;
  el.querySelector(".toast-body").textContent = message;
  el.querySelector("button").onclick = () => el.remove();
  box.appendChild(el);
  setTimeout(() => el.remove(), 4000);
}

// Escape text before putting it into HTML (prevents script injection)
function esc(v) {
  return String(v ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function pct(x) { return x === null || x === undefined ? "–" : (x * 100).toFixed(1) + "%"; }
function fmtDate(s) { return s ? new Date(s + (s.endsWith("Z") ? "" : "Z")).toLocaleString() : "–"; }

const RISK_CLASS = { Low: "success", Medium: "warning", High: "danger" };
const STATUS_CLASS = { Requested: "secondary", Booked: "primary", Completed: "success", Rejected: "danger", Cancelled: "dark" };
function riskBadge(level) { return level ? `<span class="badge text-bg-${RISK_CLASS[level]}">${esc(level)}</span>` : "–"; }
function statusBadge(s) { return `<span class="badge text-bg-${STATUS_CLASS[s] || "secondary"}">${esc(s)}</span>`; }

async function loadDisclaimer() {
  try {
    const meta = await API.get("/api/meta");
    document.querySelectorAll("[data-disclaimer]").forEach(el => el.textContent = meta.disclaimer);
    return meta;
  } catch (e) { return null; }
}
