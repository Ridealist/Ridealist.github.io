(function () {
  var root = document.querySelector('[data-work-notes]');
  if (!root) return;
  var tabs = Array.from(root.querySelectorAll('[data-work-tab]'));
  var panels = Array.from(root.querySelectorAll('[data-work-panel]'));
  var categories = Array.from(root.querySelectorAll('[data-category]'));
  root.querySelector('[data-work-tabs]').setAttribute('role', 'tablist');
  root.classList.add('has-tabs');
  tabs.forEach(function (tab) {
    tab.setAttribute('role', 'tab');
    tab.setAttribute('aria-controls', tab.hash.slice(1));
  });
  panels.forEach(function (panel) { panel.setAttribute('role', 'tabpanel'); });

  function selectFromHash() {
    var hash;
    try { hash = decodeURIComponent(location.hash.slice(1)); } catch (_) { hash = ''; }
    var target = document.getElementById(hash);
    var panel = target && target.closest('[data-work-panel]');
    if (hash && categories.some(function (category) { return category.getAttribute('data-category') === hash; })) {
      panel = document.getElementById('notes');
    }
    if (!panel || !panels.includes(panel)) panel = panels[0];
    panels.forEach(function (item) { item.hidden = item !== panel; });
    tabs.forEach(function (tab) {
      var active = tab.hash === '#' + panel.id;
      tab.setAttribute('aria-selected', String(active));
      tab.tabIndex = active ? 0 : -1;
    });
    if (target && target.matches('.work-entry')) target.open = true;
  }

  tabs.forEach(function (tab, index) {
    tab.addEventListener('click', function (event) {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      history.pushState(null, '', tab.hash);
      window.dispatchEvent(new Event('hashchange'));
    });
    tab.addEventListener('keydown', function (event) {
      var next;
      if (event.key === 'ArrowRight') next = (index + 1) % tabs.length;
      else if (event.key === 'ArrowLeft') next = (index + tabs.length - 1) % tabs.length;
      else if (event.key === 'Home') next = 0;
      else if (event.key === 'End') next = tabs.length - 1;
      else return;
      event.preventDefault();
      tabs[next].focus();
      tabs[next].click();
    });
  });
  window.addEventListener('hashchange', selectFromHash);
  window.addEventListener('popstate', selectFromHash);
  selectFromHash();
})();
