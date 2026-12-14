const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { test } = require('node:test');
const vm = require('node:vm');

const script = readFileSync(new URL('../assets/js/cv.js', 'file://' + __filename), 'utf8');
const pdf = () => new Response('%PDF-1.4\nfixture', { headers: { 'Content-Type': 'application/pdf' } });
const tick = () => new Promise(setImmediate);

function setup(responses, mobile = false) {
  function element() {
    return { hidden: true, events: {}, addEventListener(name, handler) { this.events[name] = handler; } };
  }
  const frame = element();
  const status = element();
  const reload = element();
  const document = element();
  const created = [];
  const revoked = [];
  const requests = [];
  let options;
  frame.contentWindow = { PDFViewerApplicationOptions: { setAll(value) { options = value; } } };
  document.querySelector = () => ({
    dataset: { cvPdf: 'https://docs.google.com/document/d/example/export?format=pdf', cvViewer: '/subpath/assets/pdfjs/web/viewer.html' },
    querySelector: selector => ({ iframe: frame, '[data-cv-status]': status, '[data-cv-reload]': reload })[selector]
  });
  vm.runInNewContext(script, {
    document,
    window: { matchMedia: () => ({ matches: mobile }) },
    AbortSignal,
    console: { error() {} },
    URL: {
      createObjectURL(blob) { created.push(blob); return 'blob:https://example.test/' + created.length; },
      revokeObjectURL(url) { revoked.push(url); }
    },
    fetch: async (url, init) => {
      requests.push({ url, init });
      const response = responses.shift();
      if (response instanceof Error) throw response;
      return response;
    }
  });
  return { frame, status, reload, document, created, revoked, requests, options: () => options };
}

test('loads fresh public PDF bytes and replaces the old blob on reload', async () => {
  const app = setup([pdf(), pdf()]);
  await tick();
  assert.equal(app.requests[0].init.credentials, 'omit');
  assert.equal(app.requests[0].init.cache, 'no-store');
  assert.ok(app.requests[0].init.signal instanceof AbortSignal);
  assert.equal(app.frame.hidden, false);
  assert.equal(app.frame.src, '/subpath/assets/pdfjs/web/viewer.html?file=blob%3Ahttps%3A%2F%2Fexample.test%2F1');
  assert.equal(app.created[0].type, 'application/pdf');
  app.frame.events.load();
  assert.equal(app.status.hidden, true);
  await app.reload.events.click();
  assert.equal(app.created.length, 2);
  assert.deepEqual(app.revoked, ['blob:https://example.test/1']);
  assert.equal(app.reload.disabled, false);
});

test('rejects failed exports and non-PDF responses, then permits retry', async () => {
  for (const failure of [
    new Response('Unavailable', { status: 503 }),
    new Response('<html>Sign in</html>', { headers: { 'Content-Type': 'text/html' } }),
    new Response('<html>Not a PDF</html>', { headers: { 'Content-Type': 'application/pdf' } }),
    new TypeError('Failed to fetch'),
    new DOMException('Timed out', 'TimeoutError')
  ]) {
    const app = setup([failure, pdf()]);
    await tick();
    assert.equal(app.created.length, 0);
    assert.equal(app.frame.hidden, true);
    assert.match(app.status.textContent, /could not be loaded/);
    assert.equal(app.status.hidden, false);
    assert.equal(app.reload.disabled, false);
    await app.reload.events.click();
    assert.equal(app.frame.hidden, false);
    assert.equal(app.created.length, 1);
  }
});

test('keeps the previous readable PDF when a refresh fails', async () => {
  const app = setup([pdf(), new TypeError('Offline')]);
  await tick();
  const previousSrc = app.frame.src;
  await app.reload.events.click();
  assert.equal(app.frame.src, previousSrc);
  assert.equal(app.frame.hidden, false);
  assert.deepEqual(app.revoked, []);
  assert.equal(app.status.hidden, false);
});

test('configures only its own viewer, with readable desktop/mobile defaults', async () => {
  for (const mobile of [false, true]) {
    const app = setup([pdf()], mobile);
    await tick();
    app.document.events.webviewerloaded({ detail: { source: {} } });
    assert.equal(app.options(), undefined);
    app.document.events.webviewerloaded({ detail: { source: app.frame.contentWindow } });
    assert.equal(app.options().sidebarViewOnLoad, mobile ? 0 : 2);
    assert.equal(app.options().defaultZoomValue, 'page-width');
    assert.equal(app.options().enableScripting, false);
    assert.equal(app.options().annotationEditorMode, -1);
    assert.equal(app.options().externalLinkTarget, 2);
  }
});
