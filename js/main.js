---
# Front matter, so Jekyll fills in the spoken strings from _data/i18n.yml.
---
// Site behaviors: theme toggle, code-copy, mobile menu, nav highlight,
// sticky-nav class and image zoom (GLightbox). The table of contents is built
// at build time (_plugins/post_toc.rb).
// Vanilla JS, no jQuery. The fixed-header offset for in-page jumps is CSS
// (`scroll-padding-top` in _sass/_layout.scss); this keeps its --nav-height
// in step with the bar.
document.addEventListener('DOMContentLoaded', function () {
  // Dark-mode toggle. Light is the default; dark is opt-in and persisted.
  // The OS setting is intentionally NOT followed.
  var themeToggle = document.getElementById('theme-toggle');
  if (themeToggle) {
    var themeColor = document.querySelector('meta[name="theme-color"]');
    function isDark() {
      return document.documentElement.getAttribute('data-theme') === 'dark';
    }
    function syncTheme() {
      // aria-label is static, so without this a screen-reader user cannot tell
      // whether dark mode is currently on.
      themeToggle.setAttribute('aria-pressed', isDark() ? 'true' : 'false');
      // Repaints the mobile browser's own chrome (the address bar) in the page
      // background the theme has just applied.
      if (themeColor) themeColor.setAttribute('content', getComputedStyle(document.body).backgroundColor);
    }
    syncTheme();
    themeToggle.addEventListener('click', function () {
      var next = isDark() ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', next);
      try { localStorage.setItem('theme', next); } catch (e) {}
      syncTheme();
    });
    // A switch made in another tab: follow it rather than keep the old theme.
    window.addEventListener('storage', function (e) {
      if (e.key !== 'theme' || (e.newValue !== 'dark' && e.newValue !== 'light')) return;
      document.documentElement.setAttribute('data-theme', e.newValue);
      syncTheme();
    });
  }

  // Copy button on code blocks.
  //
  // Deliberately no aria-label: per accname, aria-label wins over element
  // contents, so a static "Copy code to clipboard" froze the accessible name and
  // the "Copied"/"Failed" result — the only feedback this control exists to give —
  // was never announced. The visible text is the name, and one shared live region
  // reports the outcome. It is shared because a long post has ~50 of these.
  // The buttons' words are the site's labels (site.ui_lang, which the header
  // carries), not the post's language.
  var uiLang = (document.querySelector('.navigation') || {}).lang || '';
  var copyStatus = null;
  function announceCopy(msg) {
    if (!copyStatus) {
      copyStatus = document.createElement('span');
      copyStatus.className = 'sr-only';
      copyStatus.lang = uiLang;
      copyStatus.setAttribute('aria-live', 'polite');
      document.body.appendChild(copyStatus);
    }
    copyStatus.textContent = msg;
  }
  // A fence in a language Rouge does not know (```cedar) is a bare <pre>: give it
  // the .highlight box the button is placed in and shown by.
  document.querySelectorAll('.post-content pre:not(.highlight):not(.highlight pre)').forEach(function (pre) {
    var box = document.createElement('div');
    box.className = 'highlight';
    pre.parentNode.insertBefore(box, pre);
    box.appendChild(pre);
  });
  document.querySelectorAll('.post-content .highlight').forEach(function (block) {
    var pre = block.querySelector('pre');
    if (!pre) return;
    var btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'code-copy';
    btn.lang = uiLang;
    btn.textContent = 'Copy';
    block.style.position = 'relative';
    block.appendChild(btn);
    btn.addEventListener('click', function () {
      var code = pre.innerText;
      var done = function (ok) {
        btn.textContent = ok ? 'Copied' : 'Failed';
        announceCopy(ok ? 'Copied to clipboard' : 'Copy failed');
        setTimeout(function () { btn.textContent = 'Copy'; }, 1500);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(code).then(function () { done(true); }, function () { done(false); });
      } else {
        // Fallback for non-secure contexts / older browsers
        try {
          var ta = document.createElement('textarea');
          ta.value = code; ta.style.position = 'fixed'; ta.style.opacity = '0';
          document.body.appendChild(ta); ta.select();
          done(document.execCommand('copy'));
          document.body.removeChild(ta);
        } catch (e) { done(false); }
      }
    });
  });

  // Mobile menu toggle
  var menuToggle = document.getElementById('js-mobile-menu');
  var menu = document.getElementById('js-navigation-menu');
  if (menuToggle && menu) {
    menuToggle.addEventListener('click', function (e) {
      e.preventDefault();
      var open = menu.classList.toggle('show');
      menuToggle.setAttribute('aria-expanded', open ? 'true' : 'false');
    });
    // Escape is the expected way out of an expanded disclosure, whether focus is
    // in the menu or still on the button that opened it.
    function closeOnEscape(e) {
      if (e.key !== 'Escape' || !menu.classList.contains('show')) return;
      menu.classList.remove('show');
      menuToggle.setAttribute('aria-expanded', 'false');
      menuToggle.focus();
    }
    menu.addEventListener('keydown', closeOnEscape);
    menuToggle.addEventListener('keydown', closeOnEscape);
    // Tabbing out of the open menu would otherwise leave it covering the page
    // the focus has moved into.
    menu.addEventListener('focusout', function (e) {
      var to = e.relatedTarget; // null when focus leaves the window, not the menu
      if (!menu.classList.contains('show') || !to || menu.contains(to) || to === menuToggle) return;
      menu.classList.remove('show');
      menuToggle.setAttribute('aria-expanded', 'false');
    });
    // A tap on the page outside it closes it too, as it does in every app.
    document.addEventListener('pointerdown', function (e) {
      if (!menu.classList.contains('show') || menu.contains(e.target) || menuToggle.contains(e.target)) return;
      menu.classList.remove('show');
      menuToggle.setAttribute('aria-expanded', 'false');
    });
  }

  // Highlight the current page in the nav
  var here = window.location.pathname;
  document.querySelectorAll('.nav-link a').forEach(function (link) {
    var path = new URL(link.getAttribute('href'), window.location.origin).pathname;
    // A post sits under its section's path (/paper-reviews/…): there the link is
    // where the reader is, not the page itself.
    if (here === path || (path !== '/' && here.indexOf(path) === 0)) {
      link.classList.add('active');
      link.setAttribute('aria-current', here === path ? 'page' : 'location');
    }
  });

  // Add a class to the nav once the page is scrolled
  var nav = document.querySelector('.navigation');
  if (nav) {
    // The page starts below the fixed bar, which grows to two rows when its
    // tabs do not fit on one. The phone menu's dropdown is not the bar: there
    // the bar stays one row and the open menu covers the page on purpose.
    var wide = window.matchMedia('(min-width: 768px)'); // $tablet, as in default.html
    var syncNavHeight = function () {
      if (wide.matches) document.documentElement.style.setProperty('--nav-height', nav.offsetHeight + 'px');
      else document.documentElement.style.removeProperty('--nav-height');
    };
    new ResizeObserver(syncNavHeight).observe(nav);
    wide.addEventListener('change', syncNavHeight);
    syncNavHeight();
    window.addEventListener('scroll', function () {
      nav.classList.toggle('scrolled', window.pageYOffset > 50);
    }, { passive: true });
  }

  // GLightbox loads only on posts with a body image (_includes/footer.html).
  var lightboxScript = document.getElementById('glightbox-js');
  var lightboxCss = document.getElementById('glightbox-css');

  // Wrap plain Markdown images in a .glightbox anchor so they're zoomable too
  // (hand-written <a class="glightbox"> images are already covered).
  if (lightboxScript) document.querySelectorAll('.post-content img').forEach(function (img) {
    if (img.closest('a')) return;                 // already linked (e.g. glightbox)
    var src = img.getAttribute('src');
    if (!src) return;
    var a = document.createElement('a');
    a.href = src;
    a.className = 'glightbox';
    a.setAttribute('data-gallery', 'post-images');
    // data-title, not data-glightbox: GLightbox parses the latter by splitting on
    // ';' then ':', so alts like "TL;DR Best of N" or "Chain-of-Thought: …"
    // produced a mangled caption.
    // GLightbox writes the title as HTML, and img.alt is already decoded text:
    // an alt naming a tag ("<think> 토큰") would render, or run, as markup.
    if (img.alt) a.setAttribute('data-title', img.alt.replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }));
    img.parentNode.insertBefore(a, img);
    a.appendChild(img);
  });

  // Image zoom (GLightbox reads .glightbox elements). On close, focus returns to
  // the image that opened it, so a screen reader keeps its place.
  // Spoken, never shown, so in the page's language (_data/i18n.yml), the
  // site's for a language it does not list.
  var i18n = {{ site.data.i18n | jsonify }} || {};
  var pageLang = document.documentElement.lang;
  var words = i18n[pageLang] || i18n[pageLang.split('-')[0]] || i18n[{{ site.lang | jsonify }}] || {};
  function say(key, n) { return String(words[key] || '').replace('{n}', n); }

  // GLightbox's script and stylesheet load async (_includes/footer.html), so
  // either may arrive after this. Set up once both have: opened before its CSS
  // applied, the viewer drew at the page bottom and would not close.
  var lightboxReady = function () {
    if (window.GLightbox && lightboxCss && lightboxCss.media === 'all' && !lightboxReady.done) {
      lightboxReady.done = true;
      setupLightbox();
    }
  };
  if (lightboxScript) lightboxScript.addEventListener('load', lightboxReady);
  if (lightboxCss) lightboxCss.addEventListener('load', function () { setTimeout(lightboxReady, 0); });
  lightboxReady();

  function setupLightbox() {
    var opener = null;
    // `focused` is the class GLightbox's own Tab trap looks for; without it
    // Tab leaves the dialog.
    var focusClose = function () {
      var close = document.querySelector('.glightbox-container .gclose');
      if (close) { close.focus(); close.classList.add('focused'); }
    };
    document.addEventListener('click', function (e) {
      var link = e.target.closest && e.target.closest('.glightbox');
      if (link) opener = link; // not the lightbox's own close button
    }, true);
    // Below 769px GLightbox moves the arrows off-screen (swipe instead) but its
    // Tab trap still cycles them; take them out of it there, put them back above.
    var narrow = window.matchMedia('(max-width: 768px)');
    var syncArrows = function () {
      document.querySelectorAll('.glightbox-container .gprev, .glightbox-container .gnext').forEach(function (btn) {
        if (!btn.hasAttribute('data-order')) btn.setAttribute('data-order', btn.getAttribute('data-taborder') || '');
        if (narrow.matches) {
          btn.removeAttribute('data-taborder');
          btn.setAttribute('tabindex', '-1');
          if (document.activeElement === btn) { // it just went off-screen
            btn.classList.remove('focused');
            focusClose();
          }
        } else {
          btn.setAttribute('data-taborder', btn.getAttribute('data-order'));
          btn.removeAttribute('tabindex');
        }
      });
    };
    var lightbox = GLightbox({ selector: '.glightbox' }); // .on() does not chain
    lightbox.on('open', function () {
      // A dialog: focus moves into it, and the page behind is inert to readers.
      var box = document.querySelector('.glightbox-container');
      if (box) {
        box.setAttribute('aria-modal', 'true');
        box.setAttribute('aria-label', say('image_viewer'));
      }
      focusClose();
      syncArrows();
      narrow.addEventListener('change', syncArrows); // a tablet turning
    });
    lightbox.on('close', function () {
      narrow.removeEventListener('change', syncArrows);
      if (opener) opener.focus();
    });
  }

  // In the page's language (`words`): a Korean voice reading "Table,
  // scrollable" is unintelligible. (The visible chrome stays in ui_lang.)
  // Numbered, so a reader's landmark list tells one table from the next.
  function scrollerLabel(el) {
    var code = el.tagName === 'PRE';
    var n = Array.prototype.indexOf.call(document.querySelectorAll(code ? '.post-content pre' : '.post-content .table-container'), el) + 1;
    return say(code ? 'code_block' : 'table', n);
  }

  // A horizontally scrolling box can only be scrolled by keyboard if it is
  // focusable — Safari and Firefox have no equivalent of Chrome's keyboard-
  // focusable scrollers. This is done here rather than in the templates because
  // it depends on measurement: only containers that actually overflow become tab
  // stops, so tables that fit add nothing to the tab order.
  // Re-measured on resize, since rotating a phone changes which ones overflow.
  var scrollers = document.querySelectorAll('.post-content .table-container, .post-content pre');
  function markScrollers() {
    scrollers.forEach(function (el) {
      var overflows = el.scrollWidth > el.clientWidth + 1;
      if (overflows && !el.hasAttribute('tabindex')) {
        el.setAttribute('tabindex', '0');
        el.setAttribute('role', 'region');
        el.setAttribute('aria-label', scrollerLabel(el));
      } else if (!overflows && el.getAttribute('tabindex') === '0') {
        el.removeAttribute('tabindex');
        el.removeAttribute('role');
        el.removeAttribute('aria-label');
      }
    });
  }
  if (scrollers.length) {
    markScrollers();
    // Lazy images and MathJax can widen a table after DOMContentLoaded.
    window.addEventListener('load', markScrollers);
    var resizeTimer;
    window.addEventListener('resize', function () {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(markScrollers, 150);
    }, { passive: true });
  }

});
