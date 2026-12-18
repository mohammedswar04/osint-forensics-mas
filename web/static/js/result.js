/* Result page: evidence tabs and the post image / older copy comparison slider. */
(function () {
  "use strict";
  var motion = !!window.gsap && !window.motionReduced;
  var tabs = Array.prototype.slice.call(document.querySelectorAll('.tabs [role="tab"]'));

  function select(tab) {
    tabs.forEach(function (t) {
      var on = t === tab;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      var panel = document.getElementById(t.getAttribute("aria-controls"));
      panel.hidden = !on;
      if (on && motion) gsap.from(panel, { opacity: 0, y: 24, duration: 0.5, ease: "power3.out" });
    });
    if (window.ScrollTrigger) ScrollTrigger.refresh();
  }

  tabs.forEach(function (tab, i) {
    tab.tabIndex = tab.getAttribute("aria-selected") === "true" ? 0 : -1;
    tab.addEventListener("click", function () { select(tab); });
    tab.addEventListener("keydown", function (event) {
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      var next = tabs[(i + (event.key === "ArrowLeft" ? 1 : -1) + tabs.length) % tabs.length];
      next.focus();
      select(next);
    });
  });

  document.querySelectorAll(".compare").forEach(function (box) {
    var range = box.querySelector(".compare-range");
    if (!range) return;
    range.addEventListener("input", function () { box.style.setProperty("--pos", range.value + "%"); });
  });
})();
