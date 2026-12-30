"use strict";

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const icons = {
  globe: '<circle cx="12" cy="12" r="9.5"/><ellipse cx="12" cy="12" rx="4.1" ry="9.5"/><path d="M3 12h18"/>',
  report: '<path d="M5 2h9l5 5v15H5zM14 2v6h5M9 12h6M9 16h6"/>',
  playCircle: '<circle cx="12" cy="12" r="9.5"/><path d="m10 8 6 4-6 4z" fill="currentColor" stroke-width="1"/>',
  left: '<path d="m14.5 6-6 6 6 6"/>',
  right: '<path d="m9.5 6 6 6-6 6"/>',
  expand: '<path d="M9 4H4v5m11-5h5v5M4 15v5h5m6 0h5v-5"/>',
  play: '<path d="M7 4.5v15L20 12Z" fill="currentColor" stroke-width="1"/>',
  pause: '<path d="M8 5v14m8-14v14" stroke-width="4"/>',
  split: '<path d="M9 7 4 12l5 5m6-10 5 5-5 5" stroke-width="2.3"/>',
  up: '<path d="M12 20V4M5 11l7-7 7 7"/>',
  close: '<path d="m6 6 12 12M6 18 18 6"/>',
};
const svg = name => '<svg aria-hidden="true" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none">' + icons[name] + '</svg>';
$$("[data-icon]").forEach(node => node.innerHTML = svg(node.dataset.icon));
const set = (selector, text) => $(selector).textContent = text;
const selectOptions = (selector, entries) => {
  const el = $(selector);
  const previous = el.value;
  el.replaceChildren(...entries.map(([value, label]) => new Option(label, value)));
  if (entries.some(([value]) => String(value) === previous)) el.value = previous;
};
const toggleGroup = (group, value) => {
  $$(group + " button").forEach(button => button.setAttribute("aria-pressed", button.value === String(value)));
};
const onButton = (group, update) => {
  $$(group + " button").forEach(button => button.onclick = () => update(button.value));
};
function stepper(key, update) {
  const field = $("#" + key);
  field.onchange = update;
  const step = delta => {
    field.selectedIndex = (field.selectedIndex + delta + field.length) % field.length;
    update();
  };
  $("#prev-" + key).onclick = () => step(-1);
  $("#next-" + key).onclick = () => step(1);
}

let zh = false;
const t = (english, chinese) => zh ? chinese : english;
const pad = n => String(n).padStart(2, "0");
const translations = $$("[data-zh]").map(el => [el, el.textContent]);
const labels = $$("[data-label]").map(el => [el, el.getAttribute("aria-label")]);
for (const image of $$(".institutions img")) {
  image.title = image.dataset.name + " · " + image.alt;
}
for (const control of $$(".wipe input")) {
  const container = control.parentElement;
  const divider = document.createElement("span");
  divider.className = "divider";
  divider.innerHTML = svg("split");
  container.append(divider);
  control.oninput = () => container.style.setProperty("--split", control.value + "%");
  control.oninput();
}

// Two strips of 17 frames in a single lossless spatial layout share one clock.
const grid = $(".motion-grid");
const compactScenes = matchMedia("(max-width: 430px), (min-width: 681px) and (max-width: 1200px)");
function populateScenes() {
  selectOptions("#scene", motionExamples.map(({id, source, target}, index) => {
    const label = pad(index + 1) + "　" + source + " → " + target;
    return [id, compactScenes.matches ? label : label + " · " + String(id).padStart(4,"0")];
  }));
}
compactScenes.addEventListener("change", populateScenes);
populateScenes();
const timeline = $("#timeline");
const reel = $("#world-film");
const chapters = $$(".film-chapters button");
const framesPerSecond = 4; // 16 fps source at quarter speed in the encoded reel
let playing = !matchMedia("(prefers-reduced-motion: reduce)").matches;
let inView = false;
let tick;
for (const button of chapters) {
  const start = motionExamples[+button.value].start;
  const time = button.querySelector("time");
  time.dateTime = "PT" + start + "S";
  time.textContent = Math.floor(start / 60) + ":" + pad(Math.floor(start % 60));
}
function showFrame(n) {
  timeline.value = n;
  grid.style.setProperty("--pos", (n * 100 / 16) + "%");
  set("#counter", pad(n + 1) + " / 17");
}
function renderPair(index, frame) {
  const item = motionExamples[index];
  $("#scene").selectedIndex = index;
  grid.style.setProperty("--movie", 'url("' + new URL("site/assets/motion/" + item.id + ".webp", document.baseURI).href + '")');
  showFrame(frame);
  toggleGroup(".film-chapters", chapters.findLast(button => +button.value <= index).value);
  set("#motion-info", "OpenLAM · Wan2.2　/　" + item.source + " → " + item.target + "　/　" +
    t("Example ", "样例 ") + String(item.id).padStart(4, "0") + t(" · 17 frames", " · 17 帧"));
}
function showScene() {
  const index = $("#scene").selectedIndex;
  renderPair(index, 0);
  if (!reel.hidden) reel.currentTime = motionExamples[index].start;
}
function syncFromReel() {
  if (reel.hidden) return;
  const index = Math.max(0, motionExamples.findLastIndex(item => item.start <= reel.currentTime));
  const elapsed = reel.currentTime - motionExamples[index].start;
  const frame = Math.min(16, Math.floor(elapsed * framesPerSecond));
  if ($("#scene").selectedIndex !== index) renderPair(index, frame);
  else showFrame(frame);
}
function canPlayViewer() {
  return inView && !document.hidden && (!$("dialog[open]") || grid.closest("dialog[open]"));
}
function updatePlayback() {
  clearInterval(tick);
  $("#play").innerHTML = svg(playing ? "pause" : "play");
  $("#play").setAttribute("aria-label", playing ? t("Pause","暂停") : t("Play","播放"));
  $("#play-film").innerHTML = reel.hidden
    ? svg("playCircle") + t("Play 1080p reel", "播放 1080p 合集")
    : svg("split") + t("View current frame", "查看当前帧");
  const run = playing && canPlayViewer();
  if (!reel.hidden) {
    if (!run) reel.pause();
    else if (reel.paused) reel.play().catch(() => {});
  } else if (run) {
    tick = setInterval(() => showFrame((Number(timeline.value) + 1) % 17), 1000 / Number($("#speed").value));
  }
}
function setView(mode) {
  const watch = mode === "reel";
  if (watch) {
    const item = motionExamples[$("#scene").selectedIndex];
    reel.currentTime = item.start + Number(timeline.value) / framesPerSecond;
    playing = true;
  } else {
    if (!reel.hidden) {
      syncFromReel();
      reel.pause();
      playing = false;
    }
    grid.dataset.mode = mode;
  }
  reel.hidden = !watch;
  grid.hidden = $("#transfer .player").hidden = watch;
  $("#play-film").setAttribute("aria-pressed", watch);
  toggleGroup("#mode", mode);
  updatePlayback();
}
stepper("scene", showScene);
onButton(".film-chapters", value => {
  $("#scene").selectedIndex = +value;
  showScene();
});
onButton("#mode", setView);
$("#play-film").onclick = () => setView(reel.hidden ? "reel" : grid.dataset.mode);
reel.ontimeupdate = reel.onseeked = syncFromReel;
reel.onplay = () => { if (!reel.hidden) playing = true; };
reel.onpause = () => { if (!reel.hidden && canPlayViewer() && reel.paused) playing = false; };
$("#play").onclick = () => { playing = !playing; updatePlayback(); };
timeline.oninput = () => { playing = false; updatePlayback(); showFrame(+timeline.value); };
$("#speed").onchange = updatePlayback;
document.addEventListener("visibilitychange", updatePlayback);
new IntersectionObserver(entries => {
  inView = entries.at(-1).isIntersecting;
  updatePlayback();
}).observe($("#transfer"));


// Identical zero-based axes across datasets for each metric.
const predictionMetrics = [
  {title: "PSNR (dB) ↑", max: 25},
  {title: "SSIM ↑", max: 1},
  {title: "LPIPS ↓", max: 1},
];
for (const panel of $$(".prediction-plots")) {
  const dataset = panel.dataset.dataset;
  predictionMetrics.forEach(({title, max}, index) => {
    const plot = document.createElement("figure");
    const caption = document.createElement("figcaption");
    caption.textContent = title;
    const series = document.createElement("ul");
    for (const method of predictionResults) {
      const value = method[dataset][index];
      const row = document.createElement("li");
      if (method.name === "Wan + OpenLAM") row.classList.add("openlam-result");
      const name = document.createElement("span");
      name.textContent = method.name;
      const track = document.createElement("div");
      track.setAttribute("aria-hidden", "true");
      const bar = document.createElement("i");
      bar.style.width = (100 * Number(value) / max) + "%";
      track.append(bar);
      const label = document.createElement("b");
      label.textContent = value;
      row.append(name, track, label);
      series.append(row);
    }
    plot.append(caption, series);
    panel.append(plot);
  });
}


// Index 0 shows the mean. Indices 1–7 retain the original action token order.
let slot = 5;
const slotLabel = n => n ? t("Token ", "词元 ") + n : t("Mean", "均值");
function showSlots() {
  toggleGroup(".slots", slot);
  $("#heat").style.setProperty("--slot", slot * 100 / 7 + "%");
  set("#map-name", "RGB / " + slotLabel(slot));
}
for (let s = 0; s < 8; s++) {
  const button = document.createElement("button");
  button.value = String(s);
  button.innerHTML = "<b></b><span></span>";
  button.style.setProperty("--slot", s * 100 / 7 + "%");
  button.onclick = () => { slot = s; showSlots(); };
  $(".slots").append(button);
}
function showMaps() {
  const item = attentionExamples[$("#sample").selectedIndex];
  const frame = $("#time").value;
  // OpenLAM 14B, checkpoint 50k, final attention block.
  const block = 15;
  const path = "site/assets/attention/" + item.id + "-" + frame;
  $("#raw-frame").src = path + ".png";
  $("#maps").style.setProperty("--sheet", 'url("' + new URL(path + "-14B.webp", document.baseURI).href + '")');
  set("#map-info", "OpenLAM 14B · 50k　/　" + t("Block ","第 ") + block +
    t("", " 层") + "　/　" + item.source + " · " + item.id + t(" · frame ", " · 帧 ") +
    item.frames[frame] + t(" · 0.5 s pairs", " · 帧对间隔 0.5 秒"));
  showSlots();
}
$("#sample").onchange = showMaps;
// Move the live controls into the dialog to preserve their state, including
// the slider position, while a comparison is enlarged.
const zoom = $("#zoom");
const expanded = $("#expanded");
let anchor;
$$(".expand").forEach(button => {
  button.onclick = () => {
    const viewer = button.closest(".viewer");
    anchor = document.createComment("expanded viewer");
    viewer.before(anchor);
    expanded.append(viewer);
    zoom.showModal();
  };
});
// Scale the original figure about the point of interest. Touch scrolling and
// the keyboard can pan the viewport without changing any of the map values.
const figureControls = $("#figure-controls");
function openFigure(button) {
  const original = button.querySelector("img");
  const image = original.cloneNode();
  if (original.currentSrc) image.src = original.currentSrc;
  image.loading = "eager";
  image.draggable = false;
  expanded.append(image);
  expanded.tabIndex = 0;
  zoom.classList.add("paper-view");
  figureControls.hidden = false;
  zoom.showModal();
  let scale = 1;
  function resizeFigure(next, x = expanded.clientWidth / 2, y = expanded.clientHeight / 2) {
    const u = (expanded.scrollLeft + x) / image.clientWidth;
    const v = (expanded.scrollTop + y) / image.clientHeight;
    scale = Math.max(1, Math.min(next, 8));
    image.style.width = (scale * 100) + "%";
    image.classList.toggle("large", scale > 1);
    expanded.scrollLeft = u * image.clientWidth - x;
    expanded.scrollTop = v * image.clientHeight - y;
    $("#figure-out").disabled = scale === 1;
    $("#figure-in").disabled = scale === 8;
  }
  $("#figure-out").onclick = () => resizeFigure(scale / 2);
  $("#figure-in").onclick = () => resizeFigure(scale * 2);
  $("#figure-fit").onclick = () => resizeFigure(1);
  let drag, moved = false;
  image.onpointerdown = event => {
    moved = false;
    if (scale === 1 || event.pointerType !== "mouse" || event.button !== 0) return;
    drag = {x: event.clientX, y: event.clientY, left: expanded.scrollLeft, top: expanded.scrollTop};
    image.setPointerCapture(event.pointerId);
  };
  image.onpointermove = event => {
    if (!drag) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    if (Math.hypot(dx, dy) > 3) moved = true;
    expanded.scrollTo(drag.left - dx, drag.top - dy);
  };
  image.onlostpointercapture = () => { drag = null; };
  image.onclick = event => {
    if (moved) return;
    const box = expanded.getBoundingClientRect();
    resizeFigure(scale > 1 ? 1 : expanded.clientWidth < 660 ? 4 : 2,
      event.clientX - box.left, event.clientY - box.top);
  };
  resizeFigure(expanded.clientWidth < 660 ? 2 : 1, 0, 0);
}
$$(".paper-figure").forEach(figure => {
  const imageButton = figure.querySelector(".paper-image");
  imageButton.onclick = figure.querySelector(".figure-link").onclick = () => openFigure(imageButton);
});
zoom.onclose = () => {
  if (!figureControls.hidden) {
    zoom.classList.remove("paper-view");
    expanded.removeAttribute("tabindex");
    figureControls.hidden = true;
    $$("#figure-controls button").forEach(button => button.onclick = null);
  }
  if (anchor) {
    const viewer = expanded.firstChild;
    anchor.replaceWith(viewer);
    anchor = null;
    viewer.querySelector(".expand").focus({preventScroll: true});
  }
  expanded.replaceChildren();
};
$$("dialog").forEach(dialog => {
  dialog.querySelector(".close").onclick = () => dialog.close();
  dialog.addEventListener("click", e => {
    if (e.target !== dialog) return;
    const r = dialog.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) dialog.close();
  });
});
function localize() {
  document.documentElement.lang = zh ? "zh-CN" : "en";
  translations.forEach(([node, en]) => node.textContent = t(en, node.dataset.zh));
  labels.forEach(([node, en]) => node.setAttribute("aria-label", t(en, node.dataset.label)));
  selectOptions("#sample", attentionExamples.map(({id,source}) => [id,source + " · " + id]));
  $$(".slots span").forEach((node, i) => node.textContent = slotLabel(i));
  renderPair($("#scene").selectedIndex, +timeline.value);
  updatePlayback();
  showMaps();

}
localize();
$("#sample").value = "x14";
showMaps();
