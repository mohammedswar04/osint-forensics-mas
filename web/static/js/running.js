/* Live progress: poll the job, light up the stages, and move to the verdict when it is done. */
(function () {
  "use strict";
  var live = document.querySelector(".live");
  if (!live) return;
  var statusUrl = live.dataset.statusUrl;
  var feed = live.querySelector(".feed");
  var alertBox = live.querySelector(".alert");
  var clock = live.querySelector(".live-clock");
  var motion = !window.motionReduced;
  var started = Date.now();
  var seen = 0;
  var pulses = {};
  var STATE_AR = (window.UI && window.UI.states) || { pending: "بانتظار دوره", running: "يعمل الآن", done: "انتهى", cached: "من الذاكرة", skipped: "غير لازم هنا" };

  setInterval(function () {
    var s = Math.floor((Date.now() - started) / 1000);
    clock.textContent = String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(s % 60).padStart(2, "0");
  }, 1000);

  function pulse(node, on) {
    var id = node.dataset.node;
    if (!window.anime || !motion) return;
    if (on && !pulses[id]) {
      pulses[id] = anime.animate(node.querySelector(".dot"), {
        boxShadow: ["0 0 0 0px rgba(255,138,61,.55)", "0 0 0 14px rgba(255,138,61,0)"],
        scale: [1, 1.12, 1], duration: 1300, loop: true, ease: "outSine"
      });
    } else if (!on && pulses[id]) {
      pulses[id].pause();
      delete pulses[id];
      anime.animate(node.querySelector(".dot"), { scale: [1.5, 1], duration: 500, ease: "outBack(2)" });
    }
  }

  function render(data) {
    data.nodes.forEach(function (n) {
      var node = live.querySelector('[data-node="' + n.id + '"]');
      if (!node) return;
      node.dataset.status = n.status;
      node.querySelector(".node-state").textContent = STATE_AR[n.status] || "";
      pulse(node, n.status === "running");
    });
    data.log.slice(seen).forEach(function (entry) {
      var li = document.createElement("li");
      li.textContent = entry.text;
      feed.prepend(li);
      if (window.gsap && motion) gsap.from(li, { opacity: 0, x: -40, duration: 0.6, ease: "power3.out" });
    });
    seen = Math.max(seen, data.log.length);
  }

  function poll() {
    fetch(statusUrl, { headers: { Accept: "application/json" } })
      .then(function (r) { if (!r.ok) throw new Error(String(r.status)); return r.json(); })
      .then(function (data) {
        render(data);
        if (data.state === "done") {
          if (window.pageLeave) window.pageLeave(data.result_url, data.tone);
          else window.location.href = data.result_url;
        } else if (data.state === "failed") {
          alertBox.hidden = false;
          alertBox.textContent = data.error || (window.UI ? window.UI.stopped : "توقف التحقيق.");
        } else {
          setTimeout(poll, 1500);
        }
      })
      .catch(function () {
        alertBox.hidden = false;
        alertBox.textContent = window.UI ? window.UI.lost : "انقطع الاتصال بالخادم.";
        setTimeout(poll, 5000);
      });
  }
  poll();
})();
