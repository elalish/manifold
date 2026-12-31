// Plays animations only while they can be seen. The page has a still picture
// for each, name.still.webp. This puts a video in its place, name.mp4, which
// loads when it comes into view and is dropped when it leaves. It loads in one
// piece, because Safari would otherwise need a server that can send parts of a
// file. If there is no video, or it can't be played, name.webp is used. A click
// stops the animation and starts it again. If the reader prefers less motion,
// nothing plays before a click.
(() => {
  if (window.playsPictures) return;
  window.playsPictures = true;
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches,
        state = new WeakMap();
  const drop = (e) => {
    URL.revokeObjectURL(e.src);
    e.removeAttribute('src');
    e.load();
  };  // shows the still picture again, and frees the memory
  const load = async (e, s) => {
    if (s.loading) return;
    s.loading = true;
    try {
      const r = await fetch(s.name + '.mp4');
      if (!r.ok) throw r.status;
      const b = new Blob([await r.blob()], {type: 'video/mp4'});
      if (s.seen) {
        e.src = URL.createObjectURL(b);
        update(e);
      }
    } catch {
      s.fail();
    }
    s.loading = false;
  };
  const update = (e) => {
    const s = state.get(e), on = s.seen && !document.hidden,
          play = on && !s.paused;
    if (e.tagName == 'VIDEO') {
      if (!play)
        e.pause();
      else if (e.src)
        e.play().catch(() => {});
      else
        load(e, s);
      if (!s.seen && e.src) drop(e);
    } else {
      const src = s.name + (play ? '.webp' : '.still.webp');
      if (e.getAttribute('src') != src) e.src = src;
    }
  };
  const eye = new IntersectionObserver((list) => {
    for (const {target: e, isIntersecting} of list) {
      const s = state.get(e);
      s.seen = isIntersecting;
      clearTimeout(s.wait);
      s.wait = setTimeout(update, 150, e);
    }
  }, {threshold: .2});  // the delay skips those that only fly by
  const watch = (e, s) => {
    state.set(e, s);
    eye.observe(e);
    if (!e.closest('a')) {
      e.style.cursor = 'pointer';
      e.onclick = () => {
        s.paused = !s.paused;
        update(e);
      };
    }
  };
  const start = () => {
    for (const img of document.querySelectorAll('img[src$=".still.webp"]')) {
      const v = document.createElement('video'), s = {
        name: img.getAttribute('src').slice(0, -11),
        seen: false,
        paused: calm
      };
      for (const a of img.attributes)
        if (!['src', 'alt', 'loading'].includes(a.name))
          v.setAttribute(a.name, a.value);
      Object.assign(v, {
        muted: true,
        loop: true,
        playsInline: true,
        preload: 'none',
        poster: img.src
      });
      v.setAttribute('role', 'img');
      v.setAttribute('aria-label', img.alt);
      s.fail = () => {
        if (!v.isConnected) return;
        eye.unobserve(v);
        v.replaceWith(img);
        img.onerror = () => {
          eye.unobserve(img);
          img.onerror = null;
          img.src = s.name + '.still.webp';
        };
        watch(img, s);
      };
      v.onerror = () => {
        if (v.getAttribute('src')) s.fail();
      };
      img.replaceWith(v);
      watch(v, s);
    }
  };
  document.addEventListener('visibilitychange', () => {
    for (const e of document.querySelectorAll('video, img'))
      if (state.has(e)) update(e);
  });
  document.readyState == 'loading' ?
      document.addEventListener('DOMContentLoaded', start) :
      start();
})();
