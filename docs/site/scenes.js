"use strict";

// One pair below the opening content, one in the whitespace before the footer.
// Both scroll with the page. Measure only when the layout changes.
(() => {
  const backdrop = $(".ambient");
  const echo = $(".ambient-echo");
  const lower = $(".lower-name");
  const endName = $(".lower-name.at-end");
  const endEcho = $(".ambient-echo.at-end");
  const box = element => {
    const r = element.getBoundingClientRect();
    return { left: r.left, right: r.right, top: r.top + scrollY, bottom: r.bottom + scrollY };
  };
  function place(element, size, y, inset, vertical = false) {
    element.style.setProperty("--size", size + "px");
    element.style.setProperty("--y", y + "px");
    element.style.setProperty("--inset", inset + "px");
    element.classList.toggle("vertical", vertical);
  }
  // Align the lettering to the blue emblem, inside the expanding ripples.
  function placePair(ring, name, diameter, length, y, inset, gutter, vertical = false) {
    const mobile = backdrop.clientWidth <= 680;
    const dx = Math.min(diameter * (mobile ? .06 : .07), mobile ? 3 : 4.5);
    const dy = Math.min(diameter * (mobile ? .1 : .12), mobile ? 5 : 11);
    const ripplePadding = diameter * .29;
    const logoEdge = inset + ripplePadding;
    // Reserve the full inward drift before sizing the horizontal or rotated text.
    const widthRatio = vertical ? 176 / 730 : 1;
    const room = Math.max(6, gutter - logoEdge - dx - (mobile ? 2 : 4));
    const fittedLength = Math.min(length, room / widthRatio);
    const width = fittedLength * widthRatio;
    // The 730 × 176 crop of openlam.png has 5 transparent pixels at
    // the right and 6 at the bottom (the outer edge when rotated).
    const transparentEdge = fittedLength * (vertical ? 6 : 5) / 730;
    ring.style.setProperty("--mark-inset", ripplePadding + "px");
    place(ring, diameter, y, inset);
    place(name, fittedLength, y, logoEdge - transparentEdge + (width - fittedLength) / 2, vertical);
    ring.style.setProperty("--dx", dx + "px");
    name.style.setProperty("--dx", -dx + "px");
    for (const item of [ring, name]) item.style.setProperty("--dy", dy + "px");
  }
  function alignAccents() {
    const width = backdrop.clientWidth, height = backdrop.clientHeight;
    const narrow = width < 680;
    const strip = box($("#scene-strip"));
    const controls = box($(".scene-controls"));
    const overview = box($("#overview"));
    const short = height < strip.top + 72;

    // In phone landscape there may not be a single frame visible yet.
    // Find clearance beside the last visible row in the header instead.
    if (short) {
      const names = $$(".authors span, .roles > span, .institutions > span, .resources a").map(box);
      const edges = [...names, box($(".project-film")), strip].filter(r => r.bottom > height - 64 && r.top < height);
      const space = Math.min(164, ...edges.map(r => Math.min(r.left, width-r.right)));
      const size = Math.max(9, Math.min(48, space - 10));
      const vertical = space < 60;
      const length = vertical ? Math.min(48, (space - 9) * 3) : space - 14;
      placePair(echo, lower, size, length, height - 33, 6, space, vertical);
      return;
    }
    // Prefer the larger gutters beside Fig. 1. For a short viewport, turn the
    // lower wordmark along the video rail instead of cropping the graphic.
    const below = height - controls.bottom - 22;
    const byFigure = below >= 78 && overview.left >= Math.max(110, strip.left);
    const gutter = byFigure ? overview.left : strip.left;
    const available = Math.max(10, gutter - (narrow ? 10 : 16));
    const floor = byFigure ? height : Math.min(height, overview.top);
    const roomBelow = byFigure ? below : floor - strip.top - 14;
    const size = Math.min(available * .91, height * .22, roomBelow - 6, 244);
    const center = byFigure ? height - below/2 - 10 : Math.max(floor * .72, Math.min(floor * .83, (strip.top + strip.bottom)/2));
    const vertical = gutter < 120;
    const length = vertical ? Math.min(184, height * .28, (gutter - 9) * 2.42, roomBelow - 12)
                            : Math.min(available * .94, width * .145, 255, roomBelow / .37);
    const extent = Math.max(size / 2, length * (vertical ? .5 : 88 / 730)) + 13;
    const y = Math.max(strip.top + extent, Math.min(center, floor - extent));
    placePair(echo, lower, size, length, y, 6, gutter, vertical);
  }
  function alignFooter() {
    const width = backdrop.clientWidth;
    const footer = box($("footer"));
    const results = box($("main").lastElementChild);
    const gutter = Math.min(results.left, footer.left);
    const gap = footer.top - results.bottom;
    const marginMode = gutter >= 106;
    const y = marginMode ? footer.top - 56 : footer.top - gap / 2;
    const length = marginMode ? Math.min(gutter - 16, 222) : Math.min(width * .28, gap * 2.1);
    const diameter = marginMode ? Math.min(gutter - 16, 174) : Math.min(gap * .68, 50);
    placePair(endEcho, endName, diameter, length, y, marginMode ? 7 : 12, marginMode ? gutter : width / 2);
  }
  const pairs = [[echo, lower], [endEcho, endName]];
  const visible = new Set();
  const visibility = new IntersectionObserver(entries => {
    for (const {target, isIntersecting} of entries) {
      if (isIntersecting) visible.add(target);
      else visible.delete(target);
    }
    for (const pair of pairs) {
      const active = pair.some(mark => visible.has(mark));
      for (const mark of pair) mark.classList.toggle("in-view", active);
    }
  }, {rootMargin: "60px"});
  pairs.flat().forEach(mark => visibility.observe(mark));

  // One combined mark per stop, in a visible gap or a clear side margin.
  // Nothing is measured on the scrolling path.
  const signature = $(".scattered");
  let settleTimer;
  function dismiss() {
    clearTimeout(settleTimer);
    signature.hidden = true;
  }
  function surface() {
    if (document.hidden || motionPreference.matches || !document.body.classList.contains("ambient-on")) return;
    if (visible.size) return;
    const height = backdrop.clientHeight, width = backdrop.clientWidth;
    const top = scrollY, bottom = top + height;
    const main = box($("main"));
    if (top < 1 || bottom <= main.top || top >= main.bottom) return;
    const choices = [];
    const inset = Math.max(14, width * .04);
    const maxSize = Math.min(190, width * .37);
    function gap(start, end, left = inset) {
      const room = end - start - 8;
      const size = Math.min(maxSize, width - inset - left, room / .36);
      if (size < 79) return;
      const x = .5 - .5 * Math.cos(Math.PI * Math.random());
      choices.push({size, y: (start + end) / 2, x: left + x * (width - inset - left - size)});
    }
    let previous = Math.max(top + 18, main.top);
    for (const element of $$("main > :not(.chapter), .chapter > *")) {
      const r = box(element);
      if (r.bottom <= previous || r.bottom === r.top) continue;
      if (r.top >= bottom - 18) break;
      gap(previous, r.top);
      // Unused space to the right of a short heading can fit a wider mark.
      if (element.matches("h3, h4") && r.bottom < bottom - 18) {
        const range = document.createRange();
        range.selectNodeContents(element);
        gap(previous, r.bottom, range.getBoundingClientRect().right + 24);
      }
      previous = r.bottom;
    }
    gap(previous, Math.min(bottom - 18, main.bottom));
    if (choices.length) {
      const largest = Math.max(...choices.map(spot => spot.size));
      const roomy = choices.filter(spot => spot.size >= largest * .75);
      const {size, y, x} = roomy[Math.floor(Math.random() * roomy.length)];
      place(signature, size, y, x);
    } else {
      const gutter = Math.min(main.left, width - main.right);
      const vertical = gutter < 108;
      const size = vertical ? Math.min((gutter - 4) / .23, height * .32, 165) : Math.min(gutter - 14, maxSize);
      const center = Math.random() < .5 ? gutter / 2 : width - gutter / 2;
      place(signature, size, top + height * (.24 + Math.random() * .52), center - size / 2, vertical);
    }
    signature.hidden = false;
  }
  function onScroll() {
    dismiss();
    settleTimer = setTimeout(surface, 650);
  }
  // A cancellation from the previous stop must not clear the next timer.
  const hideSignature = () => { signature.hidden = true; };
  signature.addEventListener("animationend", hideSignature);
  signature.addEventListener("animationcancel", hideSignature);
  window.addEventListener("scroll", onScroll, {passive: true});
  window.addEventListener("resize", dismiss);
  document.addEventListener("visibilitychange", dismiss);
  const footerLayout = new ResizeObserver(alignFooter);
  [backdrop, $("#top"), $(".scene-band"), $("main"), $("footer")].forEach(el => footerLayout.observe(el));
  document.fonts.ready.then(alignFooter);
  const layout = new ResizeObserver(alignAccents);
  [backdrop, $("#top"), $(".authors"), $(".roles"), $(".scene-band"), $("#overview")].forEach(el => layout.observe(el));
  document.fonts.ready.then(alignAccents);
  alignAccents();
})();
// Only animate while catching up with a moving pointer. Keep the click
// location independent of the trailing light so the ring starts on target.
(() => {
  const light = document.createElement("span");
  light.className = "pointer-light";
  light.setAttribute("aria-hidden", "true");
  document.body.append(light);
  let x = 0, y = 0, targetX = 0, targetY = 0;
  let last = 0, queued = 0, fadeTimer, press;
  const enabled = () => !motionPreference.matches && document.body.classList.contains("ambient-on");

  function hide() {
    cancelAnimationFrame(queued);
    queued = 0;
    last = 0;
    clearTimeout(fadeTimer);
    light.classList.remove("moving");
  }
  function follow(now) {
    queued = 0;
    if (!enabled()) return hide();
    const mix = last ? 1 - Math.exp(-Math.max(1, now - last) / 53) : 1;
    last = now;
    x += (targetX - x) * mix;
    y += (targetY - y) * mix;
    light.style.transform = "translate3d(" + x + "px," + y + "px,0)";
    if (Math.abs(targetX - x) + Math.abs(targetY - y) > .4) queued = requestAnimationFrame(follow);
  }
  function spinMark(x, y) {
    const edge = Math.min(x, y, document.body.clientWidth - x, innerHeight - y);
    const diameter = Math.min(48, 2 * (edge - 1));
    if (diameter < 6) return;
    const mark = document.createElement("span");
    mark.className = "pointer-mark";
    mark.setAttribute("aria-hidden", "true");
    mark.style.width = diameter + "px";
    mark.style.left = x + "px";
    mark.style.top = y + "px";
    document.body.append(mark);
    // Keep the SVG gradient but soften it against the page.
    const spin = mark.animate([
      {transform:"rotate(0deg)", opacity:.55, easing:"cubic-bezier(.32,.08,.23,1)"},
      {transform:"rotate(360deg)", opacity:.55, offset:.8},
      {transform:"rotate(360deg)", opacity:0}
    ], {duration:950, fill:"forwards"});
    spin.onfinish = spin.oncancel = () => mark.remove();
  }
  document.addEventListener("pointermove", event => {
    if (!event.isPrimary) return;
    if (event.target.closest(".project-film")) return hide();
    if (press && Math.hypot(press.x - event.clientX, press.y - event.clientY) > 7) press = null;
    if (event.buttons || event.pointerType === "touch" || !enabled()) return;
    light.classList.remove("pressed");
    targetX = event.clientX;
    targetY = event.clientY;
    if (!queued) queued = requestAnimationFrame(follow);
    light.classList.add("moving");
    clearTimeout(fadeTimer);
    fadeTimer = setTimeout(hide, 420);
  }, {passive:true});
  document.addEventListener("pointerdown", event => {
    light.classList.add("pressed");
    hide();
    press = enabled() && event.isPrimary && event.button === 0 && !event.target.closest(".project-film")
      ? {x:event.clientX, y:event.clientY, id:event.pointerId} : null;
  }, true);
  document.addEventListener("pointerup", event => {
    if (press?.id === event.pointerId && enabled() &&
        Math.hypot(press.x - event.clientX, press.y - event.clientY) <= 7) {
      spinMark(event.clientX, event.clientY);
    }
    press = null;
  }, true);
  function reset() { press = null; hide(); }
  document.documentElement.addEventListener("pointerleave", reset);
  document.addEventListener("pointercancel", reset);
  window.addEventListener("blur", reset);
})();

// One row of 2:1 transfers and one row of 4:3 camera views move together.
(() => {
  const band = $(".scene-band");
  const strip = $(".scene-strip");
  const water = $(".water");
  water.muted = true;
  const rows = [$(".scene-track.transfers"), $(".scene-track.robots")].map(track => ({
    track, cells: [], step: 0, origin: 0, lastCenter: null
  }));
  const devices = {
    "yam-tube": "YAM", "yam-box": "YAM", "yam-capping": "YAM", "yam-socket": "YAM",
    "piper-ducks": "Piper", "piper-blocks": "Piper",
    "wuji-tube": "Wuji", "wuji-socket": "Wuji", "wuji-mug": "Wuji", "tea": "Wuji"
  };
  const order = [175, 1382, 1148, 634, 59, 1519, 934, 665, 1204, 929, 95, 225,
    "wuji-tube", "piper-blocks", "yam-box", "wuji-mug", "piper-ducks", "yam-socket", "tea", "yam-capping", "yam-tube", "wuji-socket"];
  const items = order.map(id => devices[id]
    ? {id, device: devices[id], recording: $('[data-recording="' + id + '"]')}
    : motionExamples.find(example => example.id === id));
  let distance = 0;
  let request = 0, glide = null;
  let visible = false, hover = false, drag = null, moved = false, slide = null;

  function inspect(index, preview) {
    if (!reel.hidden) setView(grid.dataset.mode);
    playing = false;
    const seconds = preview.querySelector("video")?.currentTime || 0;
    const frame = Math.min(16, Math.floor(seconds * framesPerSecond));
    renderPair(index, frame);
    updatePlayback();
    $("#scene").focus({preventScroll: true});
    $("#transfer").scrollIntoView({block: "start"});
  }

  const cells = items.map(item => {
    const button = document.createElement("button");
    button.className = "scene-pair";
    button.dataset.pair = item.id;
    button.innerHTML = '<span class="scene-caption"></span>';
    const preview = document.createElement("span");
    preview.className = item.device ? "scene-film loop" : "scene-views loop";
    preview.dataset.loop = (item.device ? "scenes/" : "world/") + item.id;
    const poster = new Image();
    poster.alt = "";
    poster.decoding = "async";
    poster.src = "site/assets/video/" + preview.dataset.loop + ".jpg";
    preview.append(poster);
    button.prepend(preview);
    previewObserver.observe(preview);
    if (item.device) {
      button.classList.add(item.device === "Wuji" ? "dex" : "robot");
      if (item.recording.hasAttribute("data-execution")) button.dataset.execution = "";
      button.setAttribute("aria-haspopup", "dialog");
    } else {
      // Only the sliding previews show 12 original frames/s. The frame viewer stays at 4.
      preview.dataset.previewRate = 12 / framesPerSecond;
      for (const text of [item.source, "→", item.target]) {
        const part = document.createElement(text === "→" ? "i" : "span");
        part.textContent = text;
        button.lastChild.append(part);
      }
    }
    button.addEventListener("click", event => {
      if (moved && event.detail) return;
      if (item.recording) showRecording(item.recording, "main");
      else inspect(motionExamples.indexOf(item), preview);
    });
    const row = rows[item.device ? 1 : 0];
    row.cells.push(button);
    row.track.append(button);
    return button;
  });
  function labelPairs() {
    cells.forEach((button, i) => {
      const {id, source, target, device, recording} = items[i];
      if (recording) {
        const label = device + " · " + recording.querySelector("strong").textContent;
        button.lastChild.textContent = label;
        button.setAttribute("aria-label", t("Play autonomous run", "播放模型自主执行录像") + " · " + label);
      } else {
        button.setAttribute("aria-label", t("Compare frames", "逐帧对比") + " · " + source + " → " + target + " · " + id);
      }
    });
  }
  labelPairs();
  band.hidden = false;

  // Reorder at the masked edges rather than duplicating any media or tab stops.
  function place() {
    const nearest = Math.round(distance);
    for (const row of rows) {
      const {cells, track, origin, step} = row;
      const count = cells.length;
      const middle = Math.floor(count / 2);
      const center = (nearest % count + count) % count;
      if (row.lastCenter !== center) {
        const focused = track.contains(document.activeElement);
        cells.forEach((cell, i) => {
          cell.style.order = (i - center + middle + count) % count;
          cell.tabIndex = i === center ? 0 : -1;
        });
        row.lastCenter = center;
        if (focused) cells[center].focus({preventScroll:true});
      }
      const x = origin - (middle + distance - nearest) * step;
      row.x = x;
      track.style.transform = "translate3d(" + x + "px,0,0)";
    }
  }
  function measure() {
    freezeGlide();
    for (const row of rows) {
      const width = row.cells[0].getBoundingClientRect().width;
      row.step = width + parseFloat(getComputedStyle(row.track).columnGap);
      row.origin = (strip.clientWidth - width) / 2;
    }
    place();
    sync();
  }
  // Buffer the next clip just before the edge. Playback still uses the
  // viewport observer, so off-screen cards never run their own play loop.
  const approaching = new IntersectionObserver(entries => {
    if (!sceneMotionAllowed() || !visible || document.hidden || $("dialog[open]")) return;
    for (const entry of entries) if (entry.isIntersecting) preparePreview(entry.target);
  }, {root: strip, rootMargin: "0px 72px"});
  measure();
  new ResizeObserver(measure).observe(strip);

  // The compositor scrolls both rows. JS only recenters when a tile wraps,
  // or when the user takes over by dragging, hovering or using the keyboard.
  function freezeGlide() {
    if (!glide) return;
    const {animations, from, to, duration} = glide;
    const progress = Math.min(1, (animations[0].currentTime || 0) / duration);
    distance = from + progress * (to - from);
    animations[0].onfinish = null;
    animations.forEach(animation => animation.cancel());
    glide = null;
    place();
  }
  function startGlide() {
    const from = distance;
    const to = Math.round(from) + .5;
    const duration = (to - from) * 5000;
    const animations = rows.map(({step, track, x}) => track.animate(
      [{transform: "translate3d(" + x + "px,0,0)"},
       {transform: "translate3d(" + (x - step * (to - from)) + "px,0,0)"}],
      {duration, fill:"forwards"}
    ));
    glide = {animations, from, to, duration};
    animations[0].onfinish = () => {
      if (glide?.animations !== animations) return;
      animations.forEach(animation => animation.cancel());
      glide = null;
      distance = to;
      place();
      sync();
    };
  }
  function easeToSelection(now) {
    if (!slide) return;
    const progress = Math.max(0, Math.min(1, (now - slide.start) / 420));
    distance = slide.from + (slide.to - slide.from) * (1 - (1 - progress) ** 3);
    place();
    if (progress < 1) request = requestAnimationFrame(easeToSelection);
    else {
      slide = null;
      sync();
    }
  }
  function sync() {
    const ready = !document.hidden && !$("dialog[open]");
    const running = ready && visible && sceneMotionAllowed();
    document.body.classList.toggle("ambient-on", ready && previewsOn);
    if (!ready || !previewsOn || motionPreference.matches) {
      $$(".pointer-mark").forEach(mark => mark.remove());
    }
    if (!ready || !previewsOn || motionPreference.matches || !CSS.supports("mask-image","radial-gradient(black,transparent)")) water.pause();
    else if (water.paused) water.play().catch(() => {}); // Keep the matching still on autoplay denial.
    if (rows[0].track.classList.contains("running") !== running) {
      for (const {track} of rows) track.classList.toggle("running", running);
      if (running) cells.forEach(cell => approaching.observe(cell.firstElementChild));
      else approaching.disconnect();
    }
    cancelAnimationFrame(request);
    if (!running || hover || drag || slide || strip.contains(document.activeElement)) {
      freezeGlide();
      if (slide && visible && ready) request = requestAnimationFrame(easeToSelection);
    } else if (!glide) startGlide();
  }
  function advance(direction) {
    freezeGlide();
    const to = Math.round(slide ? slide.to : distance) + direction;
    if (motionPreference.matches) {
      slide = null;
      distance = to;
      place();
      sync();
    } else {
      slide = {from: distance, to, start:performance.now()};
      sync();
    }
  }
  $("#scene-back").onclick = () => advance(-1);
  $("#scene-forward").onclick = () => advance(1);
  strip.onkeydown = event => {
    if (!["ArrowLeft", "ArrowRight"].includes(event.key)) return;
    event.preventDefault();
    advance(event.key === "ArrowLeft" ? -1 : 1);
  };
  strip.onpointerdown = event => {
    if (!event.isPrimary || event.button !== 0) return;
    freezeGlide();
    if (event.pointerType === "mouse") event.preventDefault();
    moved = false;
    const row = rows.find(r => r.track.contains(event.target)) || rows[0];
    drag = {id: event.pointerId, x:event.clientX, y:event.clientY, from:distance, step:row.step};
    slide = null;
  };
  strip.onpointermove = event => {
    if (!hover && event.pointerType === "mouse") {
      hover = true;
      sync();
    }
    if (!drag || drag.id !== event.pointerId) return;
    const dx = event.clientX - drag.x;
    if (!moved && (Math.abs(dx) < 6 || Math.abs(dx) < Math.abs(event.clientY - drag.y))) return;
    if (!moved) {
      strip.setPointerCapture(event.pointerId);
      strip.classList.add("dragging");
      moved = true;
    }
    distance = drag.from - dx / drag.step;
    place();
  };
  strip.onpointerleave = () => { hover = false; sync(); };
  for (const event of ["focusin", "focusout"]) strip.addEventListener(event, () => queueMicrotask(sync));
  function release(event) {
    if (!drag || drag.id !== event.pointerId) return;
    strip.classList.remove("dragging");
    drag = null;
    if (moved) advance(0);
    else sync();
  }
  window.addEventListener("pointerup", release);
  window.addEventListener("pointercancel", release);
  new IntersectionObserver(entries => {
    visible = entries.at(-1).isIntersecting;
    sync();
  }).observe(strip);
  const watcher = new MutationObserver(sync);
  $$("dialog").forEach(dialog => watcher.observe(dialog, {attributeFilter:["open"]}));
  function syncWithFilm() {
    if (!projectVideo.paused) slide = null;
    sync();
    for (const cell of cells) updateLoop(cell.firstElementChild);
  }
  for (const event of ["play", "pause", "ended", "error", "emptied"]) {
    projectVideo.addEventListener(event, syncWithFilm);
  }
  $$(".preview-switch").forEach(button => button.addEventListener("click", sync));
  motionPreference.addEventListener("change", sync);
  document.addEventListener("visibilitychange", sync);
})();
