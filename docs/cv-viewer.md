# Live CV PDF viewer

The browser fetches the public Google Docs PDF export, verifies its media type and PDF signature, and opens a same-origin blob URL in PDF.js. This preserves PDF.js's origin check without a proxy or changes to the upstream viewer. The PDF remains in the browser; the repository contains no CV snapshot. A reload replaces the blob and releases the old one. The original document and download links also work without JavaScript.

The document's own heading outline supplies navigation. PDF scripting and annotation editing are disabled; zoom, search, links, printing, download, and accessible text layers use the upstream viewer. The outline starts open above 600px and closed on smaller screens. Edits are fetched on page load or **Reload CV**, not pushed into an already-open page. Google export availability, CORS policy, and caching remain external dependencies.

External links inside the CV open in a new tab (`externalLinkTarget: 2`, PDF.js `LinkTarget.BLANK`); document outline and internal destinations remain in the viewer. PDF.js retains its default `noopener noreferrer nofollow` link attributes.

## Generated dependency

- Mozilla PDF.js **6.5.438**, legacy generic build for broader browser compatibility.
- Source: <https://github.com/mozilla/pdf.js/releases/tag/v6.5.438>
- Archive: `pdfjs-6.5.438-legacy-dist.zip`.
- SHA-256: `55138aa33b5f1f6f68809895338b947f395f344eb6381d424b2420d6daa6a844` (matches GitHub's release asset digest).
- `python3 scripts/prepare_pdfjs.py` downloads the pinned archive on every invocation, verifies it, and stages the complete runtime before replacing `assets/pdfjs/`. Download, checksum, and extraction failures leave the existing viewer intact; an installation error restores the previous directory.
- `assets/pdfjs/` is generated and ignored by Git, but included by Jekyll in the deployed site. Runtime files are unchanged; the Apache 2.0 license and bundled resource licenses are retained. No PDF.js cache is configured in CI.
- Omitted: source maps, `web/debugger.css`, `web/debugger.mjs`, and the sample `web/compressed.tracemonkey-pldi-09.pdf`.
- To upgrade, review the official release, update `VERSION` and `SHA256` together in `scripts/prepare_pdfjs.py`, and run the script. It replaces the build and web runtime together. Update this document, recheck the `webviewerloaded` hook and the options in `assets/js/cv.js`, then repeat the checks below. Do not enable the upstream debugger without restoring its files.

## Local development and CI

Run the preparation script once after a new checkout and again when changing PDF.js versions. Ordinary local Jekyll builds reuse those generated files. Every CI build downloads afresh; the step reports download, validation, extraction, and installation time together. External release availability is required for a new build, not for visitors to an already-deployed site.

## Verification

On 2026-12-01, the public PDF export contained six pages and valid outline destinations for Education, Publications, Experiences, and the other CV sections. Chrome at `http://127.0.0.1:4010/cv/` loaded the export without a proxy or credentials. Visual checks confirmed the original layout, an open heading outline, Publications/Education navigation, zoom in/out, and a successful Reload CV with a new blob URL.

Automated checks:

```sh
python3 -B -m unittest discover -s tests -p 'test_*.py'
node --test tests/cv.test.cjs
```

Preparation tests cover an empty destination, replacement of stale files, checksum/download failures, unsafe/incomplete archives, and rollback after an installation error. Build and link checks use the commands in the main README.

The first uncached preparation on the development Mac took **1.70 seconds**. All 407 generated files were byte-for-byte identical to the visually verified prototype. CI also compares the generated directory against `_site/assets/pdfjs` to catch missing or changed files in the deployed artifact; CI duration is recorded separately in the Prepare PDF.js step.

The initial prototype checks did not modify the source document to simulate an update or cover mobile devices. Production-origin CORS response headers were checked separately. After deployment, check the public CV page's loading, outline navigation, and zoom in a browser.
