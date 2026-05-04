(function () {
  'use strict';

  /* Scroll-triggered section visibility */
  var sections = document.querySelectorAll('main section');
  if (sections.length) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) e.target.classList.add('is-visible');
      });
    }, { threshold: 0.08, rootMargin: '0px 0px -40px 0px' });
    sections.forEach(function (s) { io.observe(s); });

    var first = sections[0];
    if (first) first.classList.add('is-visible');
  }

  /* Active nav link highlighting */
  var currentPath = location.pathname.replace(/\/$/, '');
  var filename = currentPath.split('/').pop();
  document.querySelectorAll('.top-nav__pages a').forEach(function (a) {
    var href = a.getAttribute('href');
    var hrefFile = href.split('/').pop();
    if (hrefFile === filename || href === filename) {
      a.classList.add('active');
    }
  });

  /* TOC scroll-spy */
  var tocLinks = document.querySelectorAll('.toc a');
  if (tocLinks.length) {
    var headings = [];
    tocLinks.forEach(function (link) {
      var id = link.getAttribute('href');
      if (id && id.startsWith('#')) {
        var el = document.getElementById(id.slice(1));
        if (el) headings.push({ el: el, link: link });
      }
    });

    function updateToc() {
      var scrollY = window.scrollY + 120;
      var active = null;
      for (var i = headings.length - 1; i >= 0; i--) {
        if (headings[i].el.offsetTop <= scrollY) {
          active = headings[i];
          break;
        }
      }
      tocLinks.forEach(function (l) { l.classList.remove('active'); });
      if (active) active.link.classList.add('active');
    }

    var tocRaf;
    window.addEventListener('scroll', function () {
      if (tocRaf) cancelAnimationFrame(tocRaf);
      tocRaf = requestAnimationFrame(updateToc);
    }, { passive: true });
    updateToc();
  }
})();
