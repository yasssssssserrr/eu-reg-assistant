# Design System — EU Regulation Assistant (Google Research Glue Edition)

Reverse-engineered from the Google Research publication page (`research.google/pubs/...` / Glue Material v27 `googleresearch.css`) and adapted logically to a bilingual EU statutory Q&A workbench.

## Core Design Principles
1. **Airy editorial restraint:** Monochrome Glue grey surfaces with **one** calm Google Blue (`#3279f9` light / `#4fa0ff` dark) reserved for links, active indicators, and citations. Zero orange, mustard, or neon clashes.
2. **Regular-weight display typography:** `Google Sans Flex` at `font-weight: 400` for headings (`h1`–`h3`, `.gr-hero-title`, `.gr-section-title`) with tight `-0.025em` tracking and generous whitespace—paired with `Roboto Mono` only for provision IDs and telemetry.
3. **Signature Google Research layout patterns:**
   - **Publication Hero (`.gr-hero`):** Editorial breadcrumb trail (`EU Regulatory Research / AI Act & GDPR`), `400`-weight title, and `2px` dot-separated metadata row (`.gr-dot-sep`) with live API status.
   - **Offset Two-Up (`.gr-two-up`):** 25% left section title & summary metadata / 75% right prose & claims—used for Grounded Summary, Grounded Refusal, and Example Queries.
   - **Small Cards (`--global-corner-radius-3: 16px`):** Thin hairline cards (`rgba(33,34,38,0.12)` light / `rgba(230,234,240,0.12)` dark) that transition smoothly into a soft hover wash (`#f8f9fc` light / `#212226` dark).
   - **High-Emphasis Pill CTAs (`9999px`):** Monochrome obsidian pill (`#121317` + `#ffffff`) in Light mode; soft-white pill (`#f8f9fc` + `#121317`) in Dark mode.

---

## Color Tokens (Google Research Glue Scale)

| Semantic Role | Light Mode (`--theme-light`) | Dark Mode (`--theme-dark`) | Glue Source Token |
|---|---|---|---|
| Canvas | `#ffffff` | `#121317` | `--glue-grey-0` / `--glue-grey-1200` |
| Sidebar | `#f8f9fc` | `#18191d` | `--glue-grey-10` / `--glue-grey-1100` |
| Surface (cards/inputs) | `#ffffff` | `#18191d` | `--glue-grey-0` / `--glue-grey-1100` |
| Hover / Reading Wash | `#f8f9fc` | `#212226` | `--glue-grey-10` / `--glue-grey-1000` |
| Chip / Subtle Pill | `#eff2f7` | `#212226` | `--glue-grey-20` / `--glue-grey-1000` |
| Hairline Divider | `rgba(33, 34, 38, 0.08)` | `rgba(230, 234, 240, 0.09)` | `--glue-grey-1000-8pct` |
| Interactive Border | `rgba(33, 34, 38, 0.14)` | `rgba(230, 234, 240, 0.14)` | `--glue-grey-1000-12pct` |
| Primary Ink | `#121317` | `#f8f9fc` | `--glue-grey-1200` / `--glue-grey-10` |
| Body Reading Copy | `#45474d` | `#cdd4dc` | `--glue-grey-800` / `--glue-grey-200` |
| Muted / Breadcrumbs | `#5f6368` | `#9aa0a6` | `--glue-grey-700` / `--glue-grey-500` |
| Primary Pill CTA | `#121317` on `#ffffff` text | `#f8f9fc` on `#121317` text | `.glue-button--high-emphasis` |
| Accent / Accordion Blue | `#3279f9` | `#4fa0ff` | `--glue-blue-600` / `--glue-blue-300` |
| Citation Chip | `#eff6ff` / `#1a73e8` | `rgba(79,160,255,0.12)` / `#9dd2ff` | `--glue-blue-*` |
| Refusal Accent | `#d93025` (tint `#fce8e6`) | `#f28b82` (tint `rgba(242,139,130,0.08)`) | Muted semantic red |
