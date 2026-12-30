"use strict";
(() => {
  const nav = document.getElementById("results");
  const overview = document.getElementById("overview");
  const rail = nav.querySelector(".nav-scroll");
  const anchors = [...nav.querySelectorAll('a[href^="#"]')];
  const sections = anchors.map(a => document.querySelector(a.hash));
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  let active = -1, scheduled = false;
  function update() {
    scheduled = false;
    // The fixed navigation never changes the positions of the figures or the video.
    const show = overview.getBoundingClientRect().bottom <= 1;
    if (show === nav.inert) {
      nav.inert = !show;
      nav.classList.toggle("in-view", show);
      nav.setAttribute("aria-hidden", String(!show));
    }
    if (!show) { active = -1; return; }
    const threshold = nav.offsetHeight + Math.min(145, innerHeight * .22);
    const end = scrollY + innerHeight >= document.documentElement.scrollHeight - 3;
    let next = end ? sections.length - 1 : 2;
    if (!end) {
      for (let n = 2; n < sections.length; n++) {
        if (sections[n].getBoundingClientRect().top <= threshold) next = n;
      }
    }
    if (active === next) return;
    active = next;
    anchors.forEach((link,i) => {
      if (i === active) link.setAttribute("aria-current","location");
      else link.removeAttribute("aria-current");
    });
    const cur = anchors[next];
    if (!rail.contains(cur)) {
      rail.scrollTo({left:rail.scrollWidth,behavior:reduced.matches ? "instant":"smooth"});
      return;
    }
    const target = cur.offsetLeft - (rail.clientWidth-cur.offsetWidth)/2;
    rail.scrollTo({left:Math.max(0,target),behavior:reduced.matches ? "instant":"smooth"});
  }
  function queue() {
    if (!scheduled) requestAnimationFrame(update);
    scheduled = true;
  }
  nav.inert = true;
  nav.setAttribute("aria-hidden","true");
  window.addEventListener("scroll",queue,{passive:true});
  window.addEventListener("resize",() => {active = -1;queue();});
  new ResizeObserver(queue).observe(document.querySelector("main"));
  update();
})();
