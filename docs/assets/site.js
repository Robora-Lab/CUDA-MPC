/* CUDA MPC documentation: the recorded flight on the landing page and the filter of the example gallery.
   Copyright (c) 2026 Babak Akbari and Melissa Greeff */
(function () {
  "use strict";

  function filter() {
    const buttons = document.querySelectorAll(".filter button"), cards = document.querySelectorAll(".card");
    buttons.forEach((b) => b.addEventListener("click", () => {
      buttons.forEach((o) => o.setAttribute("aria-pressed", String(o === b)));
      cards.forEach((c) => { c.hidden = b.dataset.tag !== "" && !c.dataset.tags.split(" ").includes(b.dataset.tag); });
    }));
  }

  function flight(box) {
    const canvas = box.querySelector("canvas"), ctx = canvas.getContext("2d");
    const button = box.querySelector("button"), slider = box.querySelector("input"), out = box.querySelector("output");
    let data, frame = 0, playing = !matchMedia("(prefers-reduced-motion: reduce)").matches, visible = true, last = 0;

    let c = {};
    function colors() {
      const style = getComputedStyle(box);
      for (const name of ["ink", "ground", "wall", "tube", "trail", "body", "edge"]) c[name] = style.getPropertyValue("--flight-" + name).trim();
    }

    function draw() {
      const k = Math.floor(frame), t = k * data.dt, dpr = window.devicePixelRatio || 1;
      const w = canvas.clientWidth, h = canvas.clientHeight;
      if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
      const wall = data.wall, s = Math.min(h / (2 * wall + 120), w / 4000);               // pixels per cm
      ctx.setTransform(s * dpr, 0, 0, -s * dpr, (w / 2 - 50 * s) * dpr, h / 2 * dpr);      // x right, y up
      const half = w / 2 / s + 60, disk = (x, y, r) => { ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); };
      ctx.clearRect(-half, -h / s, 2 * half + 200, 2 * h / s);

      ctx.strokeStyle = c.wall; ctx.lineWidth = 2 / s;                                  // walls
      for (const y of [-wall, wall]) { ctx.beginPath(); ctx.moveTo(-half, y); ctx.lineTo(half + 100, y); ctx.stroke(); }

      const plan = data.plans[k], d = data.d[k], n = plan.length / 2, [x, y] = data.x[k];
      ctx.strokeStyle = c.tube; ctx.lineWidth = 2 * d; ctx.lineCap = ctx.lineJoin = "round";   // bubble along the plan
      ctx.beginPath(); ctx.moveTo(x, y);
      for (let i = 0; i < n; i++) ctx.lineTo(plan[2 * i], plan[2 * i + 1]);
      ctx.stroke();

      ctx.save(); ctx.beginPath(); ctx.rect(-half, -wall, 2 * half + 200, 2 * wall); ctx.clip();   // obstacles end at the walls
      for (const o of data.obstacles) {
        const ox = o.p[0] + o.v[0] * t, oy = o.p[1] + o.v[1] * t, dir = Math.sign(o.v[1]);
        ctx.fillStyle = c.body; ctx.strokeStyle = c.edge; ctx.lineWidth = 1.5 / s; disk(ox, oy, o.r); ctx.fill(); ctx.stroke();
        ctx.lineWidth = 2 / s;
        ctx.beginPath(); ctx.moveTo(ox, oy - 60 * dir); ctx.lineTo(ox, oy + 60 * dir);
        ctx.moveTo(ox - 32, oy + 28 * dir); ctx.lineTo(ox, oy + 60 * dir); ctx.lineTo(ox + 32, oy + 28 * dir); ctx.stroke();
      }
      ctx.restore();

      const [gx, gy] = data.target;                                                        // target
      ctx.strokeStyle = c.ink; ctx.lineWidth = 2 / s; disk(gx, gy, 45); ctx.stroke(); disk(gx, gy, 12); ctx.fillStyle = c.ink; ctx.fill();
      ctx.strokeStyle = c.trail; ctx.lineWidth = 2 / s; ctx.beginPath();                 // where it has been
      data.x.slice(0, k + 1).forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.stroke();
      ctx.fillStyle = c.ink;                                                              // the nodes of the plan
      for (let i = 0; i < n; i++) { disk(plan[2 * i], plan[2 * i + 1], Math.max(8, 2.2 / s)); ctx.fill(); }

      ctx.strokeStyle = c.trail; ctx.lineWidth = 2.5 / s; disk(x, y, d); ctx.stroke();    // bubble and drone
      ctx.strokeStyle = c.ink; ctx.lineWidth = 9;
      ctx.beginPath(); ctx.moveTo(x - 45, y - 45); ctx.lineTo(x + 45, y + 45); ctx.moveTo(x - 45, y + 45); ctx.lineTo(x + 45, y - 45); ctx.stroke();
      for (const [a, b] of [[-45, -45], [45, 45], [-45, 45], [45, -45]]) { disk(x + a, y + b, 26); ctx.fillStyle = c.ground; ctx.fill(); ctx.stroke(); }

      slider.value = k;
      out.textContent = `${t.toFixed(1)} s, bubble ${(d / 100).toFixed(2)} m`;
    }

    function tick(now) {
      if (playing && visible && data) {
        frame += Math.min(0.1, (now - last) / 1000) / data.dt;
        if (frame >= data.plans.length + 20) frame = 0;                                    // rest at the target for a second
        const k = frame; frame = Math.min(frame, data.plans.length - 1); draw(); frame = k;
      }
      last = now;
      requestAnimationFrame(tick);
    }

    function label() { button.textContent = playing ? "Pause" : "Play"; button.setAttribute("aria-label", button.textContent); }
    button.addEventListener("click", () => { playing = !playing; label(); });
    slider.addEventListener("input", () => { playing = false; label(); frame = Number(slider.value); draw(); });
    window.addEventListener("resize", () => { if (data) { canvas.width = 0; const k = frame; frame = Math.min(frame, data.plans.length - 1); draw(); frame = k; } });
    new IntersectionObserver((e) => { visible = e[0].isIntersecting; }).observe(canvas);
    new MutationObserver(() => { colors(); if (data) { const k = frame; frame = Math.min(frame, data.plans.length - 1); draw(); frame = k; } })
      .observe(document.body, { attributeFilter: ["data-md-color-scheme"] });
    colors();
    label();
    fetch(box.dataset.src).then((r) => r.json()).then((d) => {
      data = d; slider.max = d.plans.length - 1;
      frame = playing ? 0 : 50;
      draw(); requestAnimationFrame(tick);
    });
  }

  filter();
  document.querySelectorAll(".flight").forEach(flight);
})();
