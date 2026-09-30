# DefectLens Design System Specification

## 1. Visual Identity & Design Philosophy

**DefectLens** is a high-throughput industrial vision inspection tool designed for manufacturing cleanrooms, quality assurance stations, and automated optical inspection (AOI) lines. 

Unlike generic consumer SaaS interfaces characterized by saturated purple gradients and bubbly pill shapes, DefectLens embodies an **engineered industrial telemetry aesthetic**:
- **Palette**: Deep graphite charcoal and precision warm paper foundations anchored by high-visibility **industrial amber** accents.
- **Form**: Precise 6px radius edges, hairline borders (`1px`), clean grid alignments, and high-density telemetry readouts.
- **Lighting**: Native dual-theme architecture (Dark & Light) with instant, flash-free hydration and strict WCAG contrast compliance.
- **Data First**: Monospace telemetry readouts for scores, probabilities, bounding boxes, and system states.

---

## 2. Color Tokens & Theme Architecture

The design system is implemented via Tailwind CSS v4 and CSS Custom Properties mapped inside `frontend/app/globals.css`.

### 2.1 Theme Token Values

| Token Key | CSS Variable | Dark Theme Hex | Light Theme Hex | Role & Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Background** | `--background` | `#1B1C1E` | `#FAFAF8` | Canvas foundation (deep graphite / warm cleanroom paper) |
| **Surface** | `--surface` / `--card` | `#212327` | `#FFFFFF` | Inspection panels, cards, viewport framing |
| **Surface Elevated** | `--surface-elevated` / `--popover` | `#282A30` | `#F4F3EE` | Dropdowns, dialogs, floating tooltips |
| **Border** | `--border` / `--input` | `#33353A` | `#E4E2DD` | 1px hairline precision borders and dividers |
| **Foreground (Primary)** | `--foreground` | `#ECE9E2` | `#1C1B19` | Main headings, telemetry values, primary labels |
| **Secondary / Muted** | `--muted-foreground` | `#9B9994` | `#6B6862` | Metadata, unit markers, timestamps, subtitles |
| **Muted Container** | `--muted` / `--secondary` | `#272A30` | `#F0EFEA` | Secondary button fills, disabled states, chip backgrounds |
| **Accent / Primary (Amber)** | `--accent` / `--primary` | `#F2A619` | `#B45F06` | Brand signature, active reticles, primary CTAs |
| **Accent Foreground** | `--accent-foreground` | `#1B1C1E` | `#FFFFFF` | High-contrast label on amber backgrounds |
| **Success** | `--success` | `#34D399` | `#0F766E` | Nominal status, defect-free passes, live engine online |
| **Alert / Destructive** | `--alert` / `--destructive` | `#FB7185` | `#BE123C` | Defect localized, critical warning, anomaly flag |
| **Focus Ring** | `--ring` | `#F2A619` | `#B45F06` | Accessible keyboard navigation indicator |

### 2.2 Rationale for Token Adjustments
- **Light Theme Accent (`#B45F06`)**: Pure amber `#F2A619` lacks sufficient contrast against white/warm-paper surfaces (failing WCAG AA for normal text). `#B45F06` deepens the amber into a rich industrial ochre, achieving > 4.5:1 contrast ratio while maintaining brand coherence.
- **Light Theme Success (`#0F766E`)** & **Alert (`#BE123C`)**: Adjusted from bright neon pastel to deep pine teal and crimson to satisfy AA contrast standards on light paper backgrounds.
- **Dark Theme Surface Hierarchy**: `#1B1C1E` (base) -> `#212327` (surface) -> `#282A30` (elevated) gives tactile depth without requiring harsh drop shadows.

---

## 3. Typography System

All fonts are self-hosted via `next/font/google` at build time to prevent external requests, eliminate CSP violations, and prevent font flickering.

```typescript
// frontend/app/layout.tsx
import { Space_Grotesk, Inter, JetBrains_Mono } from "next/font/google";
```

### 3.1 Font Family Roles

| Font Family | CSS Variable / Utility | Role in DefectLens |
| :--- | :--- | :--- |
| **Space Grotesk** | `--font-heading` (`font-heading`) | Page titles, section headings, brand logotype, major metric digits |
| **Inter** | `--font-sans` (`font-sans`) | Body copy, navigation links, form field inputs, documentation text |
| **JetBrains Mono** | `--font-mono` (`font-mono`) | Defect IDs, confidence scores, coordinates `[x,y,w,h]`, API tokens, latency readouts |

### 3.2 Type Scale

| Utility | Font Size | Line Height | Tracking | Primary Usage |
| :--- | :--- | :--- | :--- | :--- |
| `text-xs` | `0.75rem` (12px) | `1rem` (16px) | `tracking-wider` | Monospace tags, status pills, table headers |
| `text-sm` | `0.875rem` (14px) | `1.25rem` (20px) | `tracking-normal` | Body copy, button labels, dropdown items |
| `text-base` | `1rem` (16px) | `1.5rem` (24px) | `tracking-normal` | Primary paragraphs, input fields |
| `text-lg` | `1.125rem` (18px) | `1.75rem` (28px) | `tracking-tight` | Card headers, subsection subtitles |
| `text-xl` | `1.25rem` (20px) | `1.75rem` (28px) | `tracking-tight` | Modal titles, stat metric titles |
| `text-2xl` | `1.5rem` (24px) | `2rem` (32px) | `tracking-tight` | Section headings (H2) |
| `text-3xl` | `1.875rem` (30px) | `2.25rem` (36px) | `tracking-tight` | Major view titles (H1) |
| `text-4xl` | `2.25rem` (36px) | `2.5rem` (40px) | `tracking-tight` | Hero headlines |

---

## 4. Spacing & Radius Geometry

DefectLens adopts an intentional, precision-machined edge rather than soft, oversized radii:

- **Base Radius (`--radius`)**: `0.375rem` (6px)
- **Small Radius (`rounded-sm`)**: `0.25rem` (4px) — Badges, small inputs, chips
- **Medium Radius (`rounded-md`)**: `0.375rem` (6px) — Buttons, form controls, tabs
- **Large Radius (`rounded-lg`)**: `0.5rem` (8px) — Inspection cards, image viewports, modals
- **Full Radius (`rounded-full`)**: Status pings, circular avatar pills

---

## 5. Motion Conventions & Reduced Motion

DefectLens imports animation primitives strictly from `motion/react` (`npm install motion`), the unified successor to `framer-motion`.

### 5.1 Timing & Easing Curves

- **Micro-Interactions (Hover, Active, Toggle)**:
  - Duration: `150ms` – `200ms`
  - Easing: `easeOut` (`[0.16, 1, 0.3, 1]`)
  - Target: Buttons, nav indicators, theme switch, accordion items.
- **Section & Layout Transitions**:
  - Duration: `250ms` – `350ms`
  - Easing: `easeOut`
  - Target: Route changes, mobile drawer expansion, modal backdrop fades.

### 5.2 Strict Reduced-Motion Gating

Every non-essential animation MUST be gated through `useReducedMotion()` from `motion/react`:

```tsx
import { motion, useReducedMotion } from "motion/react";

export function Component() {
  const shouldReduceMotion = useReducedMotion();

  const animationProps = shouldReduceMotion
    ? {
        initial: { opacity: 0 },
        animate: { opacity: 1 },
        exit: { opacity: 0 },
        transition: { duration: 0.15 },
      }
    : {
        initial: { opacity: 0, y: 8, scale: 0.98 },
        animate: { opacity: 1, y: 0, scale: 1 },
        exit: { opacity: 0, y: -4, scale: 0.98 },
        transition: { duration: 0.25, ease: "easeOut" },
      };

  return <motion.div {...animationProps}>...</motion.div>;
}
```

**Rule**: Users with `prefers-reduced-motion: reduce` receive **only opacity fades**. No spatial translations (`x`, `y`), scaling, rotation, or parallax are permitted.

---

## 6. Theme Switching & Hydration

- Handled via `next-themes` with:
  - `attribute="class"`
  - `defaultTheme="system"`
  - `enableSystem={true}`
  - `suppressHydrationWarning` on the root `<html>` tag to prevent SSR mismatch flash.
- Theme state persists in `localStorage` under `theme`.
- The navigation bar includes a toggle button with an animated Sun/Moon transition that switches between light and dark modes.

---

## 7. Component Usage Rules for Future Prompts

1. **Buttons**:
   - Primary action: `<Button className="bg-accent text-accent-foreground hover:bg-accent/90 font-mono text-xs uppercase">`
   - Secondary / Action: `<Button variant="outline">` or `<Button variant="secondary">`
   - Danger / Revoke: `<Button variant="destructive">`
2. **Telemetry Displays**:
   - Always wrap confidence scores, coordinates, execution times, and IDs in `font-mono`.
   - Positive/nominal values use `text-success` or `border-success/30 bg-success/10`.
   - Anomalies/defects use `text-alert` or `border-alert/30 bg-alert/10`.
3. **Responsive Breakpoints**:
   - Mobile: `< 768px` (hamburger nav, single-column stacked cards).
   - Tablet: `768px` – `1024px` (two-column layouts, inline nav).
   - Desktop / Ultra-wide: `1024px` – `1920px+` (maximum container `max-w-7xl`, centered with clean margins).
