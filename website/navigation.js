// Shared theme preference and mobile navigation. Loaded with defer.
(function () {
  "use strict";

  const THEME_META_COLORS = {
    "atom-one-dark": "#0a0a10",
    "noah-ocean": "#07151d",
    "daylight": "#f7f7f9",
  };

  function applyTheme(themeName, persist) {
    if (!THEME_META_COLORS[themeName]) return;
    document.documentElement.setAttribute("data-theme", themeName);
    const metaTheme = document.getElementById("meta-theme-color");
    if (metaTheme) {
      metaTheme.setAttribute("content", THEME_META_COLORS[themeName]);
    }
    document.querySelectorAll("[data-theme-target]").forEach(function (btn) {
      const active = btn.getAttribute("data-theme-target") === themeName;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });
    if (persist) {
      try {
        localStorage.setItem("noah-code-theme", themeName);
      } catch (_err) {
        /* ignore storage restrictions */
      }
    }
  }

  function initTheme() {
    let saved = null;
    try {
      saved = localStorage.getItem("noah-code-theme");
    } catch (_err) {
      saved = null;
    }
    if (saved && THEME_META_COLORS[saved]) {
      applyTheme(saved, false);
    }
    const picker = document.querySelector(".theme-picker");
    document.querySelectorAll("[data-theme-target]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        const target = btn.getAttribute("data-theme-target");
        if (target) applyTheme(target, true);
        picker.open = false;
        picker.querySelector("summary").focus();
      });
    });
    document.addEventListener("click", function (event) {
      if (!picker.contains(event.target)) picker.open = false;
    });
    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && picker.open) {
        picker.open = false;
        picker.querySelector("summary").focus();
      }
    });
  }

  /* ------------------------------------------------------------------------
     Mobile Navigation Drawer
     ------------------------------------------------------------------------ */

  function initMobileNav() {
    const btn = document.getElementById("mobile-menu-btn");
    const drawer = document.getElementById("mobile-drawer");
    if (!btn || !drawer) return;

    function closeDrawer() {
      drawer.hidden = true;
      btn.setAttribute("aria-expanded", "false");
    }

    btn.addEventListener("click", function () {
      const willOpen = drawer.hidden;
      drawer.hidden = !willOpen;
      btn.setAttribute("aria-expanded", willOpen ? "true" : "false");
    });

    drawer.querySelectorAll("a").forEach(function (link) {
      link.addEventListener("click", closeDrawer);
    });
    document.addEventListener("click", function (event) {
      if (!btn.contains(event.target) && !drawer.contains(event.target)) closeDrawer();
    });

    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && !drawer.hidden) {
        closeDrawer();
        btn.focus();
      }
    });
  }

  initTheme();
  initMobileNav();
})();
