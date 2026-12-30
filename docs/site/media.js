"use strict";

const projectVideo = $("#openlam-video");
(() => {
  const video = projectVideo;
  const cover = $(".film-cover");
  video.controls = false;
  cover.hidden = false;
  cover.addEventListener("click", () => {
    cover.hidden = true;
    video.controls = true;
    video.focus({preventScroll: true});
    const rect = video.getBoundingClientRect();
    if (rect.top < 0 || rect.bottom > innerHeight) {
      video.scrollIntoView({block: "center", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth"});
    }
    // Keep native controls available for retry if the browser declines playback.
    video.play().catch(() => {});
  });
})();

// Thumbnail playback is independent of the interactive frame scrubber.
const motionPreference = matchMedia("(prefers-reduced-motion: reduce)");
let previewsOn = !motionPreference.matches;
// Hold both scene rows without changing the visitor's preview preference.
function sceneMotionAllowed() {
  return previewsOn && (projectVideo.paused || projectVideo.ended || !!projectVideo.error);
}
const visibleLoops = new Set();
// Selected camera views keep their native playback rate.
let executionRate = Number($(".execution-rate select").value);
function setExecutionRate(rate) {
  executionRate = rate;
  for (const selector of $$(".execution-rate select")) selector.value = String(rate);
  for (const clip of $$("[data-execution] .loop video")) {
    clip.defaultPlaybackRate = clip.playbackRate = rate;
  }
  if (cinema.open && !$("#cinema .execution-rate").hidden) {
    film.defaultPlaybackRate = film.playbackRate = rate;
  }
}
for (const selector of $$(".execution-rate select")) {
  selector.onchange = () => setExecutionRate(Number(selector.value));
}
function preparePreview(container) {
  let video = container.querySelector("video");
  if (!video) {
    video = document.createElement("video");
    video.preload = "auto";
    video.muted = video.defaultMuted = video.loop = video.playsInline = true;
    video.setAttribute("aria-hidden", "true");
    video.onplaying = () => video.classList.add("ready");
    video.onerror = () => video.classList.remove("ready");
    video.src = "site/assets/video/" + container.dataset.loop + ".mp4";
    const rate = container.closest("[data-execution]") ? executionRate : Number(container.dataset.previewRate || 1);
    video.defaultPlaybackRate = video.playbackRate = rate;
    container.append(video);
  }
  return video;
}
function updateLoop(container) {
  const enabled = container.closest(".scene-strip") ? sceneMotionAllowed() : previewsOn;
  const run = enabled && visibleLoops.has(container) && !document.hidden && !$("dialog[open]");
  if (!container.dataset.loop) {
    container.classList.toggle("running", run);
    return;
  }
  if (!run) {
    container.querySelector("video")?.pause();
    return;
  }
  const video = preparePreview(container);
  // The poster remains visible when the browser blocks autoplay.
  if (video.paused) video.play().catch(() => {});
}
function refreshPreviews() {
  const label = previewsOn ? t("Pause previews", "暂停预览") : t("Play previews", "播放预览");
  for (const button of $$(".preview-switch")) {
    button.innerHTML = svg(previewsOn ? "pause" : "play") + label;
  }
  visibleLoops.forEach(updateLoop);
}
const previewObserver = new IntersectionObserver(entries => {
  for (const {target, isIntersecting} of entries) {
    if (isIntersecting) visibleLoops.add(target);
    else visibleLoops.delete(target);
    updateLoop(target);
  }
});
$$(".loop").forEach(container => previewObserver.observe(container));
for (const button of $$(".preview-switch")) {
  button.onclick = () => {
    previewsOn = !previewsOn;
    refreshPreviews();
  };
}
motionPreference.addEventListener("change", () => {
  previewsOn = !motionPreference.matches;
  refreshPreviews();
});
document.addEventListener("visibilitychange", refreshPreviews);
const modalObserver = new MutationObserver(() => {
  refreshPreviews();
  updatePlayback();
});
$$("dialog").forEach(dialog => modalObserver.observe(dialog, {attributeFilter: ["open"]}));
refreshPreviews();

const cinema = $("#cinema");
const film = cinema.querySelector("video");
const views = $("#recording-views");
let recording;
function openRecording(view) {
  const main = view === "main";
  const name = main ? recording.dataset.recording : recording.dataset.alternate;
  toggleGroup("#recording-views", view);
  const subtitle = recording.querySelector("small");
  const label = recording.querySelector("strong").textContent +
    (subtitle && views.hidden ? " · " + subtitle.textContent : "");
  const type = name.split("/")[0];
  const group = recording.closest("article");
  const prefix = recording.hasAttribute("data-execution") && main
    ? t("Autonomous run", "模型自主执行") + " · "
    : type === "simulation" ? (group.dataset.benchmark
    ? group.dataset.benchmark + " · "
    : t("Task example", "任务示例") + " · " + group.querySelector("h4").textContent + " · ") : "";
  set("#film-name", prefix + label);
  film.loop = type === "world" || type === "simulation";
  film.setAttribute("aria-label", prefix + label + (views.hidden ? "" : " · " + views.querySelector("[aria-pressed=true]").textContent));
  film.poster = "site/assets/video/" + name + ".jpg";
  film.src = "site/assets/video/" + name + ".mp4";
  const execution = isExecution(recording, view);
  $("#cinema .execution-rate").hidden = !execution;
  film.defaultPlaybackRate = film.playbackRate = execution ? executionRate : 1;
  film.play().catch(() => { /* Native play control remains available. */ });
}
film.addEventListener("ratechange", () => {
  if (!cinema.open || $("#cinema .execution-rate").hidden) return;
  const menu = $("#cinema .execution-rate select");
  if (film.playbackRate !== executionRate && [...menu.options].some(o => +o.value === film.playbackRate)) {
    setExecutionRate(film.playbackRate);
  }
});
onButton("#recording-views", openRecording);
function isExecution(button, view) {
  return button.hasAttribute("data-execution") && !(view === "alternate" && button.hasAttribute("data-alt-native"));
}
function showRecording(button, view) {
  recording = button;
  views.hidden = !button.dataset.alternate;
  if (!views.hidden) {
    views.children[0].textContent = button.dataset.firstLabel;
    views.children[1].textContent = button.dataset.secondLabel;
  }
  cinema.showModal();
  openRecording(view);
}
for (const button of $$("[data-recording]")) {
  const inline = button.closest(".clip-grid");
  button.querySelector("i").insertAdjacentHTML("afterbegin", svg(inline ? "expand" : "play"));
  button.setAttribute("aria-haspopup", "dialog");
  button.onclick = () => showRecording(button, "main");
}
cinema.onclose = () => {
  film.pause();
  film.removeAttribute("src");
  film.load();
};

function applyPreviewChoice() {
  playing = previewsOn;
  updatePlayback();
  setAttentionPlayback(previewsOn);
}
motionPreference.addEventListener("change", applyPreviewChoice);
$$(".preview-switch").forEach(btn => btn.addEventListener("click", applyPreviewChoice));


// The 14B viewer uses the RGB frame and its eight-map sprite.
let attentionPlaying = previewsOn;
let attentionTimer;
const visibleAttention = new Set();
function drawAttention(frame) {
  $("#time").value = String(frame);
  showMaps();
}
function syncAttention() {
  clearInterval(attentionTimer);
  for (const button of $$(".attention-toggle")) {
    button.innerHTML = svg(attentionPlaying ? "pause" : "play") +
      (attentionPlaying ? t("Pause","暂停") : t("Play","播放"));
  }
  const covered = $("dialog[open]") && !$("#maps").closest("dialog[open]");
  if (!attentionPlaying || document.hidden || !visibleAttention.size || covered) return;
  attentionTimer = setInterval(() => drawAttention((Number($("#time").value) + 1) % 3), 800);
}
function setAttentionPlayback(on) {
  attentionPlaying = on;
  syncAttention();
}
function pauseAtFrame(frame) {
  setAttentionPlayback(false);
  drawAttention(frame);
}
$("#time").onchange = () => pauseAtFrame(Number($("#time").value));
for (const button of $$(".attention-toggle")) {
  button.onclick = () => setAttentionPlayback(!attentionPlaying);
}
const attentionObserver = new IntersectionObserver(entries => {
  for (const {target, isIntersecting} of entries) {
    if (isIntersecting) visibleAttention.add(target);
    else visibleAttention.delete(target);
  }
  syncAttention();
});
attentionObserver.observe($("#maps"));
const attentionDialogs = new MutationObserver(syncAttention);
$$("dialog").forEach(el => attentionDialogs.observe(el, {attributeFilter: ["open"]}));
document.addEventListener("visibilitychange", syncAttention);
drawAttention(0);
syncAttention();
