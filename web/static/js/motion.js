/* Shared motion: theme toggle, page transitions, word reveals and the home page's scroll story.
   GSAP + ScrollTrigger drive scroll-linked motion; Anime.js drives the small looping pieces
   (the scanned post and its stamps). With reduced motion, or if a library fails to load,
   every element simply shows in its final state. */
(function () {
  "use strict";

  var root = document.documentElement;
  var body = document.body;
  // Motion is on by default, whatever the system setting (the owner's choice, 2026-12-14);
  // the footer button turns it off and the choice is kept in this browser.
  var reduce = localStorage.getItem("motion") === "off";
  window.motionReduced = reduce;
  var motion = !!(window.gsap && window.ScrollTrigger) && !reduce;
  var pageTone = body.dataset.tone;
  var wipe = document.querySelector(".wipe");

  if (motion) {
    gsap.registerPlugin(ScrollTrigger);
    root.classList.add("js-motion");
  }

  function setTone(tone) {
    if (tone && body.dataset.tone !== tone) body.dataset.tone = tone;
  }
  window.setPageTone = setTone;

  var motionButton = document.querySelector(".motion-toggle");
  if (motionButton) {
    motionButton.hidden = false;
    motionButton.setAttribute("aria-pressed", String(!reduce));
    motionButton.textContent = window.UI ? (reduce ? window.UI.motion_on : window.UI.motion_off) : (reduce ? "تشغيل الحركة" : "إيقاف الحركة");
    motionButton.addEventListener("click", function () {
      localStorage.setItem("motion", reduce ? "on" : "off");
      window.location.reload();
    });
  }

  /* Theme ---------------------------------------------------------------------------------- */
  var themeButton = document.querySelector(".theme");
  if (themeButton) {
    themeButton.addEventListener("click", function () {
      var next = root.dataset.theme === "dark" ? "light" : "dark";
      var apply = function () {
        root.dataset.theme = next;
        localStorage.setItem("theme", next);
      };
      if (!document.startViewTransition || reduce) {
        apply();
      } else {
        // The new theme spreads out of the button as a circle.
        var box = themeButton.getBoundingClientRect();
        var x = box.left + box.width / 2;
        var y = box.top + box.height / 2;
        var radius = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
        document.startViewTransition(apply).ready.then(function () {
          root.animate(
            { clipPath: ["circle(0px at " + x + "px " + y + "px)", "circle(" + radius + "px at " + x + "px " + y + "px)"] },
            { duration: 750, easing: "cubic-bezier(.2,.7,.1,1)", pseudoElement: "::view-transition-new(root)" }
          );
        });
      }
      if (window.ScrollTrigger) setTimeout(function () { ScrollTrigger.refresh(); }, 80);
    });
  }

  /* Page transitions ----------------------------------------------------------------------- */
  // Leaving: a curtain in the next page's colour rises, then the browser navigates.
  // Arriving: the curtain is up on load and lifts away.
  function leave(href, tone, then) {
    if (!motion || !wipe) {
      if (then) then(); else window.location.href = href;
      return;
    }
    wipe.dataset.tone = tone || pageTone;
    sessionStorage.setItem("wipe", wipe.dataset.tone);
    gsap.timeline({ onComplete: function () { if (then) then(); else window.location.href = href; } })
      .set(wipe, { transformOrigin: "50% 100%" })
      .to(wipe, { scaleY: 1, duration: 0.62, ease: "expo.inOut" })
      .fromTo(".wipe-mark", { opacity: 0, yPercent: 40 }, { opacity: 1, yPercent: 0, duration: 0.35, ease: "power3.out" }, "-=0.28");
  }
  window.pageLeave = leave;

  var incoming = sessionStorage.getItem("wipe");
  sessionStorage.removeItem("wipe");
  if (incoming && motion && wipe) {
    wipe.dataset.tone = incoming;
    gsap.set(wipe, { scaleY: 1, transformOrigin: "50% 0%" });
    gsap.set(".wipe-mark", { opacity: 1 });
    gsap.timeline({ delay: 0.05 })
      .to(".wipe-mark", { opacity: 0, yPercent: -40, duration: 0.3, ease: "power2.in" })
      .to(wipe, { scaleY: 0, duration: 0.75, ease: "expo.inOut" }, "-=0.1");
  }
  // Coming back through the history cache must never show a closed curtain.
  window.addEventListener("pageshow", function (event) {
    if (event.persisted && wipe && window.gsap) gsap.set(wipe, { scaleY: 0 });
  });

  document.addEventListener("click", function (event) {
    var link = event.target.closest("a[href]");
    if (!link || !motion) return;
    if (link.target === "_blank" || link.hasAttribute("data-no-transition") || link.hasAttribute("download")) return;
    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    var url = new URL(link.href, window.location.href);
    if (url.origin !== window.location.origin) return;
    if (url.pathname === window.location.pathname && url.search === window.location.search) return;
    event.preventDefault();
    leave(url.href, link.dataset.toneNext);
  });

  document.addEventListener("submit", function (event) {
    var form = event.target;
    if (!motion || form.hasAttribute("data-no-transition") || event.defaultPrevented) return;
    event.preventDefault();
    var submitter = event.submitter;
    leave(null, form.dataset.toneNext || pageTone, function () {
      if (submitter && submitter.name) {
        var keep = document.createElement("input");
        keep.type = "hidden"; keep.name = submitter.name; keep.value = submitter.value;
        form.appendChild(keep);
      }
      form.submit();
    });
  });

  if (!motion) {
    finalState();
    return;
  }

  /* Words ---------------------------------------------------------------------------------- */
  function words(el) { return el.querySelectorAll(".wi"); }

  function revealWords(el, vars) {
    return gsap.from(words(el), Object.assign({
      yPercent: 115, rotate: 5, opacity: 0, duration: 1.05, ease: "expo.out", stagger: 0.075
    }, vars || {}));
  }

  // Headlines in the first screen play on arrival; the rest play when scrolled into view.
  var first = document.querySelector(".hero .giant, .page-head .giant, .verdict-word, .live .giant");
  var introDelay = incoming ? 0.55 : 0.15;
  if (first) revealWords(first, { delay: introDelay });
  gsap.utils.toArray(".split").forEach(function (el) {
    if (el === first || el.closest(".q")) return;
    revealWords(el, { scrollTrigger: { trigger: el, start: "top 85%", once: true } });
  });
  gsap.from(".lede, .actions, .verdict-meta, .verdict-why, .claim", {
    opacity: 0, y: 24, duration: 0.9, ease: "power3.out", stagger: 0.08, delay: introDelay + 0.35
  });

  /* Counters and bars ---------------------------------------------------------------------- */
  gsap.utils.toArray("[data-count]").forEach(function (el) {
    var target = parseFloat(el.dataset.count) || 0;
    var holder = { v: 0 };
    el.textContent = "0%";
    gsap.to(holder, {
      v: target, duration: 1.6, ease: "power3.out",
      scrollTrigger: { trigger: el, start: "top 90%", once: true },
      onUpdate: function () { el.textContent = Math.round(holder.v) + "%"; }
    });
  });
  gsap.utils.toArray(".bars, .risk-rows").forEach(function (list) {
    gsap.from(list.querySelectorAll(".bar-fill, .risk-fill"), {
      scaleX: 0, duration: 1.3, ease: "expo.out", stagger: 0.12,
      scrollTrigger: { trigger: list, start: "top 80%", once: true }
    });
  });
  gsap.utils.toArray(".answer, .risk-row, .stages li, .facts li, .case-btn").forEach(function (el) {
    gsap.from(el, { opacity: 0, y: 36, duration: 0.8, ease: "power3.out", scrollTrigger: { trigger: el, start: "top 92%", once: true } });
  });

  /* Section colours: each marked section recolours the page while it is on screen. */
  gsap.utils.toArray("[data-section-tone]").forEach(function (section) {
    if (section.classList.contains("q")) return;
    ScrollTrigger.create({
      trigger: section, start: "top 55%", end: "bottom 45%",
      onEnter: function () { setTone(section.dataset.sectionTone); },
      onEnterBack: function () { setTone(section.dataset.sectionTone); }
    });
  });

  if (body.dataset.page === "home") home();

  function home() {
    /* The scanned post: the beam passes, the noise words are struck out, three stamps land. */
    var post = document.querySelector(".post");
    gsap.from(post, { y: 120, rotate: -14, opacity: 0, duration: 1.4, ease: "expo.out", delay: introDelay + 0.2 });
    if (window.anime && post) {
      var scan = post.querySelector(".scan");
      var stamps = post.querySelectorAll(".stamp");
      var wait = function (ms) { return new Promise(function (r) { setTimeout(r, ms); }); };
      stamps.forEach(function (s) { s.style.opacity = 0; });
      var running = true;
      new IntersectionObserver(function (entries) { running = entries[0].isIntersecting; }).observe(post);
      (async function loop() {
        await wait(1600);
        for (;;) {
          if (!running || document.hidden) { await wait(500); continue; }
          await anime.animate(scan, { translateY: ["-110%", "470%"], opacity: [0, 1, 1, 0], duration: 1700, ease: "inOutSine" });
          post.classList.add("cleaned");
          await wait(350);
          await anime.animate(stamps, { scale: [2.4, 1], opacity: [0, 1], delay: anime.stagger(420), duration: 620, ease: "outBack(1.9)" });
          anime.animate(post, { translateX: [0, -6, 5, -3, 0], duration: 360, ease: "outSine" });
          await wait(2800);
          await anime.animate(stamps, { opacity: 0, scale: 0.9, duration: 380, ease: "inQuad" });
          post.classList.remove("cleaned");
          await wait(600);
        }
      })();
    }

    /* The three questions: the stage is pinned and each question takes the screen in turn. */
    var qs = gsap.utils.toArray(".q");
    if (qs.length) {
      var tl = gsap.timeline({
        scrollTrigger: {
          trigger: ".q-stage", start: "top top", end: "+=" + qs.length * 110 + "%", pin: true, scrub: 0.8,
          onUpdate: function (self) {
            var i = Math.min(qs.length - 1, Math.floor(self.progress * qs.length));
            setTone(qs[i].dataset.sectionTone);
          },
          onLeaveBack: function () { setTone("cobalt"); }
        }
      });
      qs.forEach(function (q, i) {
        var bits = q.querySelectorAll(".q-num, p");
        tl.from(words(q), { yPercent: 120, rotate: 6, opacity: 0, stagger: 0.06, duration: 0.6, ease: "power3.out", immediateRender: true });
        tl.from(bits, { opacity: 0, y: 40, duration: 0.4, immediateRender: true }, "<0.2");
        tl.to({}, { duration: 0.6 });
        if (i < qs.length - 1) {
          tl.to(words(q), { yPercent: -120, rotate: -4, opacity: 0, stagger: 0.04, duration: 0.5, ease: "power2.in" });
          tl.to(bits, { opacity: 0, y: -30, duration: 0.3 }, "<");
        }
      });
    }

    /* The pipeline slides sideways while the page scrolls down. In RTL the track overflows to
       the left, so it moves right; in LTR (English) it moves left. */
    var trackSign = document.documentElement.dir === "ltr" ? -1 : 1;
    var track = document.querySelector(".track");
    if (track) {
      var distance = function () { return Math.max(0, track.scrollWidth - window.innerWidth); };
      gsap.to(track, {
        x: function () { return trackSign * distance(); }, ease: "none",
        scrollTrigger: {
          trigger: ".pipeline", start: "top top", end: function () { return "+=" + distance(); },
          pin: true, scrub: 0.8, invalidateOnRefresh: true,
          onEnter: function () { setTone("edited"); }, onEnterBack: function () { setTone("edited"); }
        }
      });
    }

    /* The closing line drifts with the scroll. */
    gsap.fromTo(".marquee", { xPercent: -8 }, {
      xPercent: 18, ease: "none",
      scrollTrigger: { trigger: ".closer", start: "top bottom", end: "bottom top", scrub: true }
    });
  }

  function finalState() {
    var post = document.querySelector(".post");
    if (post) post.classList.add("cleaned");
  }
})();
