import React from 'react';

// TODO: Implement DefectLens inspection dashboard (drag-and-drop image upload, real-time prediction viewer,
// tabbed Grad-CAM / Attention Rollout / Fusion Importance / Gemini reasoning explanations, inspection history, and metrics).
export default function App() {
  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      {/* Top Navbar */}
      <header className="border-b border-slate-800 bg-slate-900/60 backdrop-blur px-6 py-4 flex items-center justify-between">
        <div className="flex items-center space-x-3">
          <div className="h-8 w-8 rounded-lg bg-indigo-500/20 border border-indigo-500/40 flex items-center justify-center font-bold text-indigo-400">
            DL
          </div>
          <div>
            <h1 className="text-lg font-semibold tracking-tight text-white">DefectLens</h1>
            <p className="text-xs text-slate-400">Adaptive Vision Defect Detection</p>
          </div>
        </div>
        <div className="flex items-center space-x-2 text-xs text-slate-400">
          <span className="inline-flex items-center rounded-full bg-amber-500/10 px-2.5 py-0.5 font-medium text-amber-400 border border-amber-500/20">
            Scaffolding Phase
          </span>
          <span className="text-slate-600">•</span>
          <span>Target: bottle</span>
        </div>
      </header>

      {/* Main Container */}
      <main className="flex-1 max-w-5xl mx-auto px-6 py-12 flex flex-col items-center justify-center text-center">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-indigo-500/10 border border-indigo-500/30 text-indigo-300 text-xs font-medium mb-6">
          <span>College Major Project</span>
          <span>•</span>
          <span>CNN + Swin ViT Hierarchical Adaptive Fusion</span>
        </div>

        <h2 className="text-4xl sm:text-5xl font-extrabold tracking-tight text-white max-w-3xl leading-tight">
          Explainable Industrial Surface Defect Detection
        </h2>

        <p className="mt-4 text-base sm:text-lg text-slate-400 max-w-2xl">
          Hierarchical fusion of CNN local texture and Swin Transformer global context with learned gating,
          accompanied by Grad-CAM, Attention Rollout, Fusion Importance, and Gemini Multimodal Reasoning.
        </p>

        {/* Dashboard Placeholder Banner */}
        <div className="mt-10 w-full max-w-2xl rounded-2xl border border-slate-800 bg-slate-900/40 p-8 shadow-2xl backdrop-blur">
          <div className="flex items-center justify-center w-12 h-12 rounded-xl bg-indigo-500/10 text-indigo-400 mx-auto mb-4 border border-indigo-500/20">
            <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M19 11H5m14 0a2 2 0 012 2v6a2 2 0 01-2 2H5a2 2 0 01-2-2v-6a2 2 0 012-2m14 0V9a2 2 0 00-2-2M5 11V9a2 2 0 012-2m0 0V5a2 2 0 012-2h6a2 2 0 012 2v2M7 7h10" />
            </svg>
          </div>
          <h3 className="text-lg font-semibold text-slate-200">DefectLens Dashboard Module</h3>
          <p className="mt-2 text-sm text-slate-400 leading-relaxed">
            The full interactive inspection dashboard (image upload, localization overlay, explainability tabs,
            historical audit log, and defect analytics) will be implemented in subsequent phases.
          </p>
          <div className="mt-6 flex flex-wrap items-center justify-center gap-2 text-xs text-slate-400">
            <span className="px-2.5 py-1 rounded bg-slate-800 border border-slate-700">Grad-CAM</span>
            <span className="px-2.5 py-1 rounded bg-slate-800 border border-slate-700">Attention Rollout</span>
            <span className="px-2.5 py-1 rounded bg-slate-800 border border-slate-700">Fusion Importance</span>
            <span className="px-2.5 py-1 rounded bg-slate-800 border border-slate-700">Gemini Reasoning</span>
          </div>
        </div>
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-800 px-6 py-4 text-center text-xs text-slate-500">
        Adaptive Vision Defect Detection • Scaffolded Repository Skeleton
      </footer>
    </div>
  );
}
