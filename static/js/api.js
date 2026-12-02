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
      if (Array.isArray(msg)) msg = msg.map(friendlyError).join(" ");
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

// Turn a FastAPI/Pydantic validation error into a sentence a person can act on,
// e.g. "Hospital admissions (past year) must be 30 or less."
function friendlyError(e) {
  const key = e.loc.slice(-1)[0];
  const name = (window.FIELD_LABELS && window.FIELD_LABELS[key]) || String(key).replace(/_/g, " ");
  const n = e.ctx && (e.ctx.le ?? e.ctx.ge ?? e.ctx.min_length ?? e.ctx.max_length);
  if (e.type === "less_than_equal") return `${name} must be ${n} or less.`;
  if (e.type === "greater_than_equal") return `${name} must be ${n} or more.`;
  if (e.type === "string_too_short") return `${name} must be at least ${n} characters.`;
  if (e.type === "string_too_long") return `${name} must be at most ${n} characters.`;
  return `${name}: ${e.msg}.`;
}

// Redirect to the login page if the user is not logged in with the right role
function requireRole(role) {
  const u = API.user();
  if (!API.token() || !u || u.role !== role) { window.location.href = "/"; return null; }
  renderHeader(role);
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
    d.className = "dd-toasts";
    d.setAttribute("role", "status");
    d.setAttribute("aria-live", "polite");
    document.body.appendChild(d);
    return d;
  })();
  const el = document.createElement("div");
  el.className = `dd-toast ${type}`;
  el.innerHTML = `<span></span><button type="button" aria-label="Dismiss">&times;</button>`;
  el.querySelector("span").textContent = message;
  el.querySelector("button").onclick = () => el.remove();
  box.appendChild(el);
  setTimeout(() => el.remove(), 4500);
}

// ---- Shared top bar ----------------------------------------------------
const BRAND_SVG = `<svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true"><rect x="1" y="12" width="4" height="9" fill="#2747C9"/><rect x="9" y="6" width="4" height="15" fill="#2747C9"/><rect x="17" y="1" width="4" height="20" fill="#111827"/></svg>`;
const TABS = {
  patient: [["/patient.html", "Risk check"], ["/records.html", "My records"]],
  hospital: [["/hospital.html", "Bookings"]],
  government: [["/government.html", "State dashboard"]],
};
// Fills <header id="dd-header"> with the brand, the role's tabs and the signed-in user.
function renderHeader(role) {
  const el = document.getElementById("dd-header");
  if (!el) return;
  const u = API.user() || {};
  const here = window.location.pathname;
  const tabs = (TABS[role] || []).map(([href, label]) =>
    `<a class="dd-tab ${here === href ? "active" : ""}" href="${href}" ${here === href ? 'aria-current="page"' : ""}>${label}</a>`).join("");
  const roleName = { patient: "Patient", hospital: "Hospital", government: "Health Department" }[role] || "";
  el.className = "dd-header";
  el.innerHTML = `<div class="inner">
      <div class="dd-left"><a class="dd-brand" href="${homeFor(role)}">${BRAND_SVG}<span>ReadmitIQ</span></a>
        <nav class="dd-tabs" aria-label="Main">${tabs}</nav></div>
      <div class="dd-user"><span><span data-username></span>${(u.full_name || "").includes(roleName) || role === "hospital" ? "" : " · " + roleName}</span>
        <button type="button" class="btn btn-sm btn-ghost" onclick="API.logout()">Sign out</button></div>
    </div>`;
  el.querySelectorAll("[data-username]").forEach(n => n.textContent = u.full_name || u.username || "");
}

// Escape text before putting it into HTML (prevents script injection)
function esc(v) {
  return String(v ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function pct(x) { return x === null || x === undefined ? "–" : (x * 100).toFixed(1) + "%"; }
function fmtDate(s) { return s ? new Date(s + (s.endsWith("Z") ? "" : "Z")).toLocaleString() : "–"; }

const RISK_LEVELS = ["Low", "Medium", "High"];
const STATUSES = ["Requested", "Booked", "Completed", "Rejected", "Cancelled"];
function riskBadge(level) { return RISK_LEVELS.includes(level) ? `<span class="pill risk-${level}">${esc(level)}</span>` : "–"; }
function statusBadge(s) { return `<span class="pill ${STATUSES.includes(s) ? "st-" + s : ""}">${esc(s)}</span>`; }
function fmtDay(s) { return s ? new Date(s + (s.endsWith("Z") ? "" : "Z")).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" }) : "–"; }

async function loadDisclaimer() {
  try {
    const meta = await API.get("/api/meta");
    document.querySelectorAll("[data-disclaimer]").forEach(el => el.textContent = meta.disclaimer);
    return meta;
  } catch (e) { return null; }
}
