/* Investigate page: switch between URL, upload and saved cases; drag and drop an image. */
(function () {
  "use strict";
  var bench = document.querySelector(".workbench");
  if (!bench) return;
  var tabs = bench.querySelectorAll(".modes [data-mode]");
  var panels = bench.querySelectorAll("[data-panel]");
  var modeInput = bench.querySelector('input[name="mode"]');
  var motion = !!window.gsap && !window.motionReduced;

  function show(mode, animate) {
    bench.dataset.modeCurrent = mode;
    tabs.forEach(function (tab) { tab.setAttribute("aria-selected", String(tab.dataset.mode === mode)); });
    if (modeInput && mode !== "demo") modeInput.value = mode;
    panels.forEach(function (panel) {
      var visible = panel.dataset.panel.split(" ").indexOf(mode) !== -1;
      panel.hidden = !visible;
      if (visible && animate && motion) {
        // fromTo, not from: switching tabs again mid-animation must still end fully visible.
        gsap.fromTo(panel.children, { opacity: 0, y: 22 }, { opacity: 1, y: 0, duration: 0.5, ease: "power3.out", stagger: 0.05, overwrite: true });
      }
    });
    var url = new URL(window.location.href);
    url.searchParams.set("mode", mode);
    url.searchParams.delete("error");
    history.replaceState(null, "", url);
  }

  tabs.forEach(function (tab) {
    tab.addEventListener("click", function () { show(tab.dataset.mode, true); });
    tab.addEventListener("keydown", function (event) {
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      var list = Array.prototype.slice.call(tabs);
      // In RTL, the left arrow moves to the next tab.
      var step = event.key === "ArrowLeft" ? 1 : -1;
      var next = list[(list.indexOf(tab) + step + list.length) % list.length];
      next.focus();
      show(next.dataset.mode, true);
    });
  });
  var initial = Array.prototype.find.call(tabs, function (t) { return t.getAttribute("aria-selected") === "true"; });
  show(initial ? initial.dataset.mode : "url", false);

  // Publishing the image is asked only when it will be checked; unticking the check withdraws it.
  var imageCheck = bench.querySelector('input[name="image_check"]');
  var consentRow = bench.querySelector(".consent-check");
  if (imageCheck && consentRow) {
    var consent = consentRow.querySelector("input");
    var syncConsent = function () {
      consentRow.hidden = !imageCheck.checked;
      consent.disabled = !imageCheck.checked;
      if (!imageCheck.checked) consent.checked = false;
    };
    imageCheck.addEventListener("change", syncConsent);
    syncConsent();
  }

  // The native input keeps the picker and submits yyyy-mm-dd; only the shown text is replaced.
  var dateBox = bench.querySelector(".date-box");
  if (dateBox) {
    var dateInput = dateBox.querySelector("input");
    var dateText = dateBox.querySelector("bdi");
    var syncDate = function () {
      var parts = dateInput.value.split("-");
      dateText.textContent = parts.length === 3 ? parts[1] + "/" + parts[2] + "/" + parts[0] : "mm/dd/yyyy";
      dateBox.classList.toggle("filled", parts.length === 3);
    };
    ["input", "change"].forEach(function (name) { dateInput.addEventListener(name, syncDate); });
    window.addEventListener("pageshow", syncDate);  // the browser may restore a value on "back"
    dateBox.classList.add("ready");
    syncDate();
  }

  var drop = bench.querySelector(".drop");
  if (drop) {
    var input = drop.querySelector('input[type="file"]');
    var hint = drop.querySelector(".drop-hint");
    ["dragenter", "dragover"].forEach(function (name) {
      drop.addEventListener(name, function (event) { event.preventDefault(); drop.classList.add("over"); });
    });
    ["dragleave", "drop"].forEach(function (name) {
      drop.addEventListener(name, function () { drop.classList.remove("over"); });
    });
    drop.addEventListener("drop", function (event) {
      event.preventDefault();
      if (event.dataTransfer.files.length) { input.files = event.dataTransfer.files; input.dispatchEvent(new Event("change")); }
    });
    input.addEventListener("change", function () {
      if (input.files.length) hint.textContent = (window.UI ? window.UI.chosen : "الصورة المختارة: ") + input.files[0].name;
    });
  }
})();
