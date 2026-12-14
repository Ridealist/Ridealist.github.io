(function () {
  var reader = document.querySelector("[data-cv-pdf]");
  if (!reader) return;

  var frame = reader.querySelector("iframe");
  var status = reader.querySelector("[data-cv-status]");
  var reload = reader.querySelector("[data-cv-reload]");
  var pdfUrl;

  // Configure the unmodified PDF.js viewer before it initializes.
  document.addEventListener("webviewerloaded", function (event) {
    if (event.detail.source !== frame.contentWindow) return;
    frame.contentWindow.PDFViewerApplicationOptions.setAll({
      disablePreferences: true,
      enableScripting: false,
      annotationEditorMode: -1,
      externalLinkTarget: 2, // PDF.js LinkTarget.BLANK opens external links in a new tab.
      sidebarViewOnLoad: window.matchMedia("(max-width: 600px)").matches ? 0 : 2,
      defaultZoomValue: "page-width",
      viewOnLoad: 1
    });
  });

  frame.addEventListener("load", function () {
    if (frame.src) status.hidden = true;
  });

  async function loadCV() {
    reload.disabled = true;
    status.hidden = false;
    status.textContent = "Loading the latest CV…";
    try {
      var response = await fetch(reader.dataset.cvPdf, {
        credentials: "omit",
        cache: "no-store",
        signal: AbortSignal.timeout(30000)
      });
      if (!response.ok) throw new Error("CV export failed: " + response.status);
      var pdf = await response.blob();
      if (!pdf.type.startsWith("application/pdf") || await pdf.slice(0, 5).text() !== "%PDF-") {
        throw new Error("CV export did not return a PDF");
      }
      var previousUrl = pdfUrl;
      pdfUrl = URL.createObjectURL(pdf);
      // A same-origin blob lets the stock viewer open Google's cross-origin export.
      frame.src = reader.dataset.cvViewer + "?file=" + encodeURIComponent(pdfUrl);
      frame.hidden = false;
      if (previousUrl) URL.revokeObjectURL(previousUrl);
    } catch (error) {
      status.textContent = "The latest CV could not be loaded. Try Reload CV, or use Google Docs / Download PDF above.";
      console.error("CV loading failed", error);
    } finally {
      reload.disabled = false;
    }
  }

  reload.hidden = false;
  reload.addEventListener("click", loadCV);
  loadCV();
})();
