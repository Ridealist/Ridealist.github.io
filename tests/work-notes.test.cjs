const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { test } = require('node:test');
const vm = require('node:vm');
const { join } = require('node:path');

function setup(hash = '') {
  function element(attrs = {}) {
    return {
      attrs, hidden: false, events: {}, classList: { add() {}, toggle() {} },
      getAttribute(key) { return this.attrs[key]; },
      setAttribute(key, value) { this.attrs[key] = value; },
      addEventListener(key, fn) { (this.events[key] ||= []).push(fn); },
      fire(key, event = {}) { (this.events[key] || []).forEach(fn => fn.call(this, { preventDefault() {}, ...event })); },
      click() { this.fire('click'); },
      focus() { this.focused = true; },
      matches() { return false; },
      querySelector() { return null; },
    };
  }
  const panels = ['projects', 'studies', 'notes'].map(id => ({ ...element(), id, closest() { return this; } }));
  const tabs = panels.map(panel => ({ ...element(), hash: '#' + panel.id }));
  const categories = ['', 'hci', 'llm'].map(category => ({ ...element({ 'data-category': category, href: category ? '#' + category : '#notes' }), id: category, closest: () => panels[2] }));
  const posts = Array.from({ length: 12 }, (_, i) => element({ 'data-categories': i < 2 ? 'hci' : 'llm' }));
  const group = { ...element(), querySelectorAll: () => posts };
  const chips = { querySelectorAll: () => categories, querySelector: () => categories[0] };
  const moreButton = element();
  const more = { ...element(), querySelector: () => moreButton };
  const tablist = element();
  const entry = { ...element(), id: 'teameet', closest: () => panels[0], matches: s => s === '.work-entry' };
  const root = {
    ...element(), querySelector: () => tablist,
    querySelectorAll: selector => ({ '[data-work-tab]': tabs, '[data-work-panel]': panels, '[data-category]': categories })[selector],
  };
  const location = { hash, pathname: '/work-notes/', host: 'localhost' };
  const window = { ...element(), dispatchEvent(event) { this.fire(event.type); } };
  const document = {
    querySelector: selector => ({ '[data-work-notes]': root, '[data-blog-categories]': chips, '[data-show-more]': more })[selector] || null,
    querySelectorAll: selector => selector === '[data-blog-year]' ? [group] : [],
    getElementById: id => id ? [...panels, ...categories, entry].find(e => e.id === id) : null,
  };
  const context = vm.createContext({ document, window, location, Event,
    history: { pushState(_, __, url) { location.hash = url.startsWith('#') ? url : ''; } },
  });
  for (const file of ['site.js', 'work-notes.js']) {
    vm.runInContext(readFileSync(join(__dirname, '../assets/js', file), 'utf8'), context);
  }
  return { panels, tabs, categories, posts, more, moreButton, entry, location,
    navigate(hash, type = 'hashchange') { location.hash = hash; window.fire(type); },
  };
}

test('tabs use URL state, keyboard navigation, browser history, and project deep links', () => {
  const app = setup();
  assert.deepEqual(app.panels.map(p => p.hidden), [false, true, true]);
  app.tabs[0].fire('keydown', { key: 'End' });
  assert.equal(app.location.hash, '#notes');
  assert.equal(app.tabs[2].tabIndex, 0);
  assert.equal(app.tabs[2].focused, true);
  app.navigate('#studies', 'popstate');
  assert.deepEqual(app.panels.map(p => p.hidden), [true, false, true]);
  app.navigate('#teameet');
  assert.equal(app.panels[0].hidden, false);
  assert.equal(app.entry.open, true);
});

test('category deep links select Notes; All stays in Notes and Show all works', () => {
  const app = setup('#hci');
  assert.equal(app.panels[2].hidden, false);
  assert.equal(app.posts.filter(p => !p.hidden).length, 2);
  app.categories[0].click();
  assert.equal(app.location.hash, '#notes');
  assert.equal(app.panels[2].hidden, false);
  assert.equal(app.posts.filter(p => !p.hidden).length, 10);
  assert.equal(app.more.hidden, false);
  app.moreButton.click();
  assert.equal(app.posts.filter(p => !p.hidden).length, 12);
  assert.equal(app.more.hidden, true);
  app.navigate('#hci', 'popstate');
  assert.equal(app.posts.filter(p => !p.hidden).length, 2);
});

test('invalid and selector-shaped fragments fall back without throwing', () => {
  for (const hash of ['#%E0%A4%A', '#%22%5D', '#unknown']) {
    const app = setup(hash);
    assert.deepEqual(app.panels.map(p => p.hidden), [false, true, true]);
    assert.equal(app.posts.filter(p => !p.hidden).length, 10);
  }
});
