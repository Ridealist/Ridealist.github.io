---
layout: default
title: CV
permalink: /cv/
noindex: true
sitemap: false
---
{%- assign cv = site.data.profile.cv -%}
{%- if cv.google_doc %}
{%- assign doc_base = "https://docs.google.com/document/d/" | append: cv.google_doc %}
<div class="cv-reader" data-cv-pdf="{{ doc_base }}/export?format=pdf" data-cv-viewer="{{ '/assets/pdfjs/web/viewer.html' | relative_url }}">
  <div class="cv-actions">
    <button type="button" data-cv-reload hidden>Reload CV</button>
    <a href="{{ doc_base }}/edit" target="_blank" rel="noopener">Google Docs</a>
    <a href="{{ doc_base }}/export?format=pdf">Download PDF</a>
  </div>
  <p class="cv-status" role="status" data-cv-status hidden></p>
  <noscript><p>Open Google Docs or download the PDF using the links above to read the CV.</p></noscript>
  <iframe class="cv-embed" title="Junbo Koh — CV with zoom and document outline" hidden></iframe>
</div>
<script src="{{ '/assets/js/cv.js' | relative_url }}" defer></script>
{%- elsif cv.url %}
<p><a href="{{ cv.url }}" target="_blank" rel="noopener">Open the CV</a></p>
{%- else %}
<p>CV will be available soon.</p>
{%- endif %}
