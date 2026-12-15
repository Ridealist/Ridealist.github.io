const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');

const html = readFileSync(join(__dirname, 'work-notes.html'), 'utf8');
// Read this mockup's controls and targets; simulate clicks without host APIs.
const elements = [...html.matchAll(/<(?:div|section|button|p)\b([^>]*)>/g)].map(([, source]) => {
  const attrs = Object.fromEntries([...source.matchAll(/([\w-]+)(?:="([^"]*)")?/g)].map(([, k, v]) => [k, v ?? '']));
  return {
    attrs, id: attrs.id, hidden: 'hidden' in attrs, events: {},
    dataset: Object.fromEntries(Object.entries(attrs).filter(([k]) => k.startsWith('data-')).map(([k, v]) => [k.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase()), v])),
    setAttribute(k, v) { this.attrs[k] = v; },
    getAttribute(k) { return this.attrs[k]; },
    addEventListener(k, fn) { this.events[k] = fn; },
    click() { this.events.click(); },
    focus() {},
  };
});
const byId = id => elements.find(e => e.id === id);
const root = byId('work-notes-options');
root.querySelectorAll = selector => {
  const [, key, value] = selector.match(/^\[([\w-]+)(?:="([^"]*)")?\]$/);
  return elements.filter(e => key in e.attrs && (value === undefined || e.attrs[key] === value));
};
root.querySelector = selector => byId(selector.slice(1));
assert.match(html, /<meta name="viewport"/);
assert.doesNotMatch(html, /viz-carousel|window\.openai|globalThis\.Tweak/);
for (const e of elements.filter(e => e.attrs['aria-controls'])) assert.ok(byId(e.attrs['aria-controls']));
runInNewContext(html.match(/<script>([\s\S]*?)<\/script>/)[1], { document: { getElementById: byId } });

const buttons = root.querySelectorAll('[data-variant-target]');
assert.equal(buttons.length, 3);
assert.equal(byId('wn-summary').hidden, false);
assert.equal(root.querySelectorAll('[data-variant]').filter(e => !e.hidden).length, 1);
for (const button of [...buttons, buttons[0]]) {
  button.click();
  assert.equal(button.attrs['aria-pressed'], 'true');
  assert.equal(byId(button.dataset.variantTarget).hidden, false);
  assert.equal(root.querySelectorAll('[data-variant]').filter(e => !e.hidden).length, 1);
}
buttons[1].click();
byId('wn-tab-notes').click();
root.querySelectorAll('[data-topic]').find(e => e.dataset.topic === 'HCI').click();
assert.equal(byId('wn-panel-notes').hidden, false);
assert.equal(root.querySelectorAll('[data-note-topic]').filter(e => !e.hidden).length, 2);
buttons[2].click(); buttons[1].click();
assert.equal(byId('wn-panel-notes').hidden, false);
assert.equal(root.querySelectorAll('[data-note-topic]').filter(e => !e.hidden).length, 2);
console.log('PASS: standalone variant controls, tab/filter behavior, and state retained across variants.');
