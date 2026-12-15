# Junbo Koh — Academic Homepage

[![Build and deploy](https://github.com/Ridealist/Ridealist.github.io/actions/workflows/pages.yml/badge.svg)](https://github.com/Ridealist/Ridealist.github.io/actions/workflows/pages.yml)

Source of [ridealist.github.io](https://ridealist.github.io): an academic homepage built with Jekyll. The design is adapted from the [Bay](https://github.com/eliottvincent/bay) theme by Eliott Vincent, with the layout modeled on [jeongeonpark.com](https://jeongeonpark.com/).

![Bay theme demo](docs/bay-screenshot.png)
*The original [Bay](https://github.com/eliottvincent/bay) theme demo (screenshot from the Bay repository, ISC License).*

## Table of contents

1. [Site structure](#site-structure)
2. [Editing content](#editing-content)
    1. [Header](#header)
    2. [Footer](#footer)
    3. [Home page and news](#home-page-and-news)
    4. [Publications](#publications)
    5. [Study & Notes](#study--notes)
    6. [Blog](#blog)
    7. [CV](#cv)
3. [Development](#development)
4. [Deployment](#deployment)
5. [Credits](#credits)
6. [License](#license)

## Site structure

| Page | Source | Content |
|---|---|---|
| Home `/` | `index.md` | Intro text, profile photo, News |
| Current Projects `/projects/` | `projects.md` | Selected research systems from `_data/projects.yml` |
| Publications `/publications/` | `publications.md` | Generated from `_data/publications.yml` |
| Study & Notes `/work-notes/` | `work-notes.html` | Project/research history, study groups, and study notes |
| Blog `/blog/` | `blog.md` | Posts in `_posts/`, grouped by year, with a category filter |
| CV `/cv/` | `cv.md` | Loads the latest Google Docs PDF with zoom and a heading outline |

Most content lives in YAML files under `_data/`, so day-to-day updates rarely need HTML changes.

## Editing content

> `_config.yml` is not reloaded by `jekyll serve`. Restart the server after editing it. Changes to `_data/`, pages and posts reload automatically.

### Header

The top navigation is set in `_config.yml`. Pages appear in the order listed. `url` is relative to the site root.

```yml
title: "Junbo Koh"
# tagline: "EdTech @ SNU"   # shown next to the name

header:
  pages:
    - name: Home
      url: /
    - name: Publications
      url: /publications/
    - name: Study & Notes
      url: /work-notes/
    - name: CV
      url: /cv/
```

### Footer

The footer has a CONTACT column and a FOLLOW column, also in `_config.yml`. `icon` takes a [Font Awesome 6](https://fontawesome.com/search?ic=free) or [Academicons](https://jpswalsh.github.io/academicons/) class. `value` is the text shown; if omitted, `name` is shown.

```yml
footer:
  contact:
    - name: Email
      value: "gtkobo92@snu.ac.kr"
      url: "mailto:gtkobo92@snu.ac.kr"
      icon: "fas fa-envelope"
  follow:
    - name: Google Scholar
      url: "https://scholar.google.com/citations?user=2hDR1lgAAAAJ&hl=en"
      icon: "ai ai-google-scholar"
    - name: GitHub
      url: "https://github.com/Ridealist/"
      icon: "fab fa-github"
```

### Home page and news

- **Intro text:** edit `index.md`.
- **Profile photo:** set `avatar` in `_data/profile.yml`. It spans the content width above the introduction.
  The current presentation photo's crop is set in `_sass/_home.scss`; adjust it when replacing the photo.
  Strip location metadata before adding a phone photo, for example: `ffmpeg -i photo.jpeg -map_metadata -1 assets/img/profile.jpg`.
- **News:** add items to `_data/news.yml`. They are sorted newest first, and `text` supports Markdown.

```yml
items:
  - date: 2026-06-24
    text: "Paper accepted to [AIED 2026](https://www.aied-conference.org/2026/)!"
```

### Publications

Add entries to `_data/publications.yml`. Each key is one section on the page, shown in this order; empty sections are hidden. Entries appear in the order written.

| Key | Section title |
|---|---|
| `preprints` | Preprints |
| `conferences` | Conference and Journal Papers |
| `demos` | Posters, Demos, Workshop Papers |

```yml
conferences:
  - title: "Paper title"
    authors: "**Junbo Koh**, Coauthor A, and Coauthor B"   # Markdown; bold your name
    venue: "AIED 2026: The 27th International Conference on Artificial Intelligence in Education"
    url: "https://doi.org/..."          # optional; makes the title a link
    note: "Best Paper"                  # optional, shown in orange
    image: "/assets/img/publications/teaser.png"   # optional teaser image
    id: "short-name"                    # optional anchor: /publications/#short-name
    links:                              # optional, shown after the venue
      - label: "DOI"
        url: "https://doi.org/..."
```

### Study & Notes

`/work-notes/` combines historical project/research activities, study groups, and the existing posts in three tabs. Projects are the default view. Direct links use `#studies`, `#notes`, a post category such as `#hci`, or an activity ID such as `#teameet`. Without JavaScript, all three sections remain readable.

- Edit `_data/work.yml` to update project/research and study-group entries. Entries appear in the written order, newest start date first. `content` accepts Markdown; `links` contains external or site links; `materials` contains local attachment links.
- Keep representative research systems on `Current Projects`; `Study & Notes` records participation, roles, implementation, and learning history. Related papers link to existing publication entries.
- Existing post URLs, content, comments, and the `/blog/` archive are preserved. Both lists use `_includes/study-notes.html` and the same category filter.
- Selected Notion attachments are copied into `assets/files/work-notes/`. The original `Private & Shared/` export is ignored by Git and excluded from Jekyll. The missing `Untitled 4–6` images and excluded AI challenge PPTX have no generated links.
- Historical descriptions do not claim that old prototypes are still operating or repeat outdated manuscript-review status. External service availability and attachment contents have not been re-audited.

Validation: Jekyll build, internal references, Node/Python checks, and Chrome desktop/375px mobile checks for tabs, category filtering, details, menus, and post navigation. The existing `multi-categorical-classification` post has missing notebook images and retains its CI exception; original post content is preserved.

### Blog

Posts live in `_posts/` (subfolders are fine) as `YYYY-MM-DD-title.md`. Post URLs are `/<category>/<title>/`.

```yml
---
title: "Post title"
categories:
  - llm
toc: true        # optional: table of contents from h2/h3 headings
use_math: true   # optional: MathJax
comments: false  # optional: comments (utterances) are on by default
---
```

- Category display names (e.g. `llm` → "LLM") are set in `_data/categories.yml`. A category not listed there is shown as its slug.
- Post category links open `/work-notes/#<category>`. Existing `/blog/#<category>` links continue to work.
- Comments use [utterances](https://utteranc.es/) and are stored as issues in this repository.

### CV

The CV page fetches the latest PDF export directly from Google Docs when opened or when **Reload CV** is clicked. The browser opens the PDF in the bundled PDF.js viewer, preserving the original CV layout and providing zoom, search, text selection, and a clickable heading outline. No PDF snapshot is committed, and document edits need no site rebuild or separate server. An already-open page does not poll for changes; reload to fetch a new export, subject to Google's export/cache delay.

Keep section titles formatted as headings in Google Docs so they appear in the exported PDF outline. The outline starts open on desktop and can be toggled with the sidebar button; small screens start with it closed to leave room for the document. The doc must be shared as **Anyone with the link: Viewer**. Fetching omits credentials and relies on Google's cross-origin export support. If export fails, the page offers a retry and keeps the Google Docs and PDF download links available.

`assets/js/cv.js` connects the document to the unmodified Mozilla viewer in `assets/pdfjs/`. That directory is generated by `scripts/prepare_pdfjs.py` and ignored by Git; it is included in the deployed site. See `docs/cv-viewer.md` for version, checks, and update notes. The source document is set in `_data/profile.yml`:

```yml
cv:
  google_doc: "1PGgf..."                          # ID from docs.google.com/document/d/<ID>/edit
  url: "https://docs.google.com/document/d/..."   # fallback link if google_doc is empty
```

## Development

Requires Ruby 3.1+, Bundler, and Python 3.9+. The PDF.js preparation script uses only Python's standard library.

```sh
bundle install
python3 scripts/prepare_pdfjs.py    # first checkout or after changing the pinned PDF.js version
bundle exec jekyll serve            # http://localhost:4000, with live reload
```

Check internal links and images the same way CI does:

```sh
bundle exec jekyll build
bundle exec htmlproofer _site --disable-external --ignore-files "/multi-categorical-classification/"
```

The CV and navigation checks use Python and Node.js 22+ without installed packages:

```sh
python3 -B -m unittest discover -s tests -p 'test_*.py'
node --test tests/*.test.cjs
```

| Path | Purpose |
|---|---|
| `_layouts/` | `default`, `home`, `page`, `post` (`posts` is an alias for older posts) |
| `_includes/` | Head, header, footer, news table, publication entry |
| `_sass/`, `assets/css/main.scss` | Styles; colors and fonts are variables at the top of `main.scss` |
| `assets/js/site.js` | Mobile menu, table of contents, blog category filter |
| `assets/js/work-notes.js` | Accessible tabs, history navigation, category/activity deep links |

## Deployment

The site is built and deployed by GitHub Actions ([`.github/workflows/pages.yml`](.github/workflows/pages.yml)), not by the built-in GitHub Pages build, which runs an older Jekyll (3.10).

- **Pull requests to `master`:** build the site and check internal links and images.
- **Pushes to `master`:** build, check, and deploy to GitHub Pages.

Before Jekyll builds, CI downloads the pinned official PDF.js release, verifies its SHA-256, and prepares the viewer. There is no PDF.js download cache. A download, checksum, or preparation failure stops the build before deployment. The preparation step prints its elapsed time. The site's existing Ruby dependency cache is unchanged.

The repository setting **Settings → Pages → Build and deployment → Source** must be **GitHub Actions**.

## Credits

- Design adapted from [Bay](https://github.com/eliottvincent/bay) by Eliott Vincent (ISC License).
- Page layout inspired by [jeongeonpark.com](https://jeongeonpark.com/); publication sections inspired by [yoonsu0816.github.io](https://yoonsu0816.github.io/).
- Icons from [Font Awesome](https://fontawesome.com/) and [Academicons](https://jpswalsh.github.io/academicons/).

## License

The source code is released under the [MIT License](LICENSE). This covers the code only: blog posts, publication data, the CV, and images are © Junbo Koh, all rights reserved. Bay's ISC license notice is included in [`LICENSE`](LICENSE).
