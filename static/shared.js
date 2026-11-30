const DEFAULT_DEMO_USER = {
  id: 1,
  first_name: "R. K.",
  last_name: "Sharma",
  full_name: "R. K. Sharma",
  email: "admin@landpredict.gov.in",
  organization: "MoSPI Infrastructure Monitoring",
  role: "Administrator",
  permissions: {
    can_create_project: true,
    can_edit_project: true,
    can_delete_project: true,
    can_predict_delay: true,
    can_access_portals: true,
    can_manage_users: true,
    can_export_reports: true,
  },
};

function getCurrentUser() {
  try {
    const raw = localStorage.getItem("landpredict_user");
    if (raw) return JSON.parse(raw);
  } catch (_) {}
  localStorage.setItem("landpredict_user", JSON.stringify(DEFAULT_DEMO_USER));
  return DEFAULT_DEMO_USER;
}

function setCurrentUser(user) {
  localStorage.setItem("landpredict_user", JSON.stringify(user));
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function riskPill(risk) {
  const r = risk || "Low";
  return `<span class="risk-pill risk-${escapeHtml(r)}">${escapeHtml(r)}</span>`;
}

function showToast(msg) {
  let container = document.getElementById("toastContainer");
  if (!container) {
    container = document.createElement("div");
    container.id = "toastContainer";
    container.className = "toast-container";
    document.body.appendChild(container);
  }
  const el = document.createElement("div");
  el.className = "toast";
  el.innerHTML = `<i class="fa-solid fa-circle-check" style="color:#38bdf8;"></i><span>${escapeHtml(msg)}</span>`;
  container.appendChild(el);
  setTimeout(() => el.remove(), 3500);
}

const PRISM_SVG = `
  <svg width="22" height="22" viewBox="0 0 24 24" fill="none" aria-hidden="true">
    <path d="M12 2L21 19H3L12 2Z" stroke="white" stroke-width="2" stroke-linejoin="round"/>
    <path d="M12 2V19M12 11L21 19M12 11L3 19" stroke="rgba(255,255,255,0.65)" stroke-width="1.5"/>
  </svg>
`;

function renderAppChrome({ pageTitle, pageSubtitle, activeNav }) {
  getCurrentUser();

  const navItems = [
    { href: "dashboard.html", icon: "fa-table-columns", label: "Dashboard", key: "dashboard" },
    { href: "projects.html", icon: "fa-folder-open", label: "Projects", key: "projects" },
    { href: "gisMap.html", icon: "fa-earth-asia", label: "GIS & Portals", key: "gis" },
    { href: "createProject.html", icon: "fa-plus", label: "Create Project", key: "create" },
    { href: "Analytics.html", icon: "fa-chart-column", label: "Analytics", key: "analytics" },
    { href: "aiPrediction.html", icon: "fa-brain", label: "AI Prediction", key: "predict" },
    { href: "reports.html", icon: "fa-file-lines", label: "Reports", key: "reports" },
  ];

  const sidebar = document.getElementById("app-sidebar");
  if (sidebar) {
    sidebar.innerHTML = `
      <div class="logo">
        <div class="logo-icon">${PRISM_SVG}</div>
        <div class="logo-text">
          <h2>PRISM</h2>
        </div>
      </div>
      <nav class="sidebar-menu">
        ${navItems
          .map(
            (n) => `
          <a href="/${n.href}" class="nav-link ${activeNav === n.key ? "active" : ""}">
            <i class="fa-solid ${n.icon}"></i>
            <span>${n.label}</span>
          </a>`
          )
          .join("")}
      </nav>
      <div class="sidebar-bottom">
        <a href="/settings.html" class="nav-link ${activeNav === "settings" ? "active" : ""}">
          <i class="fa-solid fa-gear"></i>
          <span>Settings</span>
        </a>
        <button id="logoutBtn" class="nav-link logout-button" type="button">
          <i class="fa-solid fa-right-from-bracket"></i>
          <span>Logout</span>
        </button>
      </div>
    `;
  }

  const header = document.getElementById("app-header");
  if (header) {
    header.innerHTML = `
      <div class="header-left">
        <button class="menu-btn" id="menuBtn" type="button"><i class="fa-solid fa-bars"></i></button>
        <div>
          <h1>${escapeHtml(pageTitle)}</h1>
          <p>${escapeHtml(pageSubtitle)}</p>
        </div>
      </div>
      <div class="header-right">
        <div class="dataset-status">
          <span>Predictive Risk Intelligence for Site &amp; Land Management.</span>
        </div>
      </div>
    `;
  }

  document.getElementById("menuBtn")?.addEventListener("click", () => {
    sidebar?.classList.toggle("open");
  });

  document.getElementById("logoutBtn")?.addEventListener("click", () => {
    localStorage.removeItem("landpredict_user");
    window.location.href = "/login.html";
  });
}
