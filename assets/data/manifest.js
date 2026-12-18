/*
 * GeoRay project page: all numbers and panel manifests live here.
 * Values are taken from the tables and figures of the arXiv paper.
 * Edit this file, not the page code, when numbers change.
 */
window.GEORAY_DATA = {
  models: {
    dinov2:  { name: "DINOv2",  full: "DINOv2-L/14",  family: "semantic", tag: "Semantic",    color: "#a3afc0" },
    dinov3:  { name: "DINOv3",  full: "DINOv3-L/16",  family: "semantic", tag: "Semantic",    color: "#6b7a90" },
    vggt:    { name: "VGGT",    full: "VGGT-1B",      family: "geo3d",    tag: "3D geometry", color: "#a8b0f6" },
    lingbot: { name: "LingBot", full: "LingBot-L/16", family: "geo2d",    tag: "2D structure", color: "#5458e8" },
    xsa:     { name: "+ XSA",   full: "LingBot + XSA", family: "ours",    tag: "Ours",        color: "#fdba74" },
    esr:     { name: "+ ESR",   full: "LingBot + ESR", family: "ours",    tag: "Ours",        color: "#fb923c" },
    georay:  { name: "GeoRay",  full: "GeoRay",        family: "ours",    tag: "Ours",        color: "#ea580c" },
    // Stages of one scan (hero) and edge predictions by depth (method); not models, same component.
    scan:    { name: "X-ray scan", full: "X-ray scan",       family: "stage", tag: "Input",            color: "#6b7a90" },
    edges:   { name: "Edges",      full: "Object edges",     family: "stage", tag: "Predicted by GeoRay", color: "#0891b2" },
    detect:  { name: "Detection",  full: "Detection",        family: "stage", tag: "GeoRay output",    color: "#16a36a" },
    b6:      { name: "Block 6",    full: "Edges at block 6",  family: "edge", tag: "Gate 1",           color: "#a5e3ef" },
    b12:     { name: "Block 12",   full: "Edges at block 12", family: "edge", tag: "Gate 2",           color: "#5cc7db" },
    b18:     { name: "Block 18",   full: "Edges at block 18", family: "edge", tag: "Gate 3",           color: "#22a6c0" },
    b24:     { name: "Block 24",   full: "Edges at block 24", family: "edge", tag: "Last block",       color: "#0891b2" },
    fused:   { name: "Fused",      full: "Fused edge map",    family: "edge", tag: "Sent to the detector pyramid", color: "#ea580c" }
  },

  // AP vs IoU threshold, macro-average over six datasets (single: paper Fig. 1; mixed: same evaluation of the paper's models).
  apIou: {
    thresholds: [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
    single: {
      dinov2:  [78.0, 76.9, 75.2, 72.8, 69.4, 63.4, 55.3, 43.9, 28.4, 8.4],
      dinov3:  [76.8, 75.6, 74.0, 71.4, 67.8, 62.3, 54.3, 43.7, 29.2, 9.4],
      vggt:    [72.6, 71.7, 70.4, 68.4, 65.0, 59.8, 53.3, 43.8, 30.6, 11.5],
      lingbot: [77.7, 76.7, 75.2, 72.9, 69.7, 64.9, 58.0, 48.2, 34.0, 13.0]
    },
    mixed: {
      dinov2:  [82.2, 80.8, 78.8, 75.8, 71.7, 65.5, 57.2, 45.2, 28.5, 8.6],
      dinov3:  [80.8, 79.4, 77.5, 74.5, 69.9, 63.6, 54.9, 43.3, 26.9, 8.5],
      vggt:    [80.1, 79.0, 77.5, 75.1, 71.4, 65.9, 58.2, 48.4, 32.9, 12.4],
      lingbot: [82.3, 81.3, 79.6, 77.1, 73.2, 67.5, 59.9, 49.6, 34.6, 13.3],
      georay:  [84.2, 83.3, 82.1, 80.3, 77.7, 73.5, 66.8, 56.8, 40.6, 17.3]
    }
  },

  // Average AP(50:95) over six datasets, single vs mixed training (all values from Tab. 3).
  singleMixed: [
    { id: "dinov2",  single: 57.2, mixed: 59.5 },
    { id: "dinov3",  single: 56.5, mixed: 58.0 },
    { id: "vggt",    single: 54.8, mixed: 60.2 },
    { id: "lingbot", single: 59.1, mixed: 61.9 },
    { id: "georay",  single: 65.5, mixed: 66.3 }
  ],

  // Oracle analysis, single-dataset training (Tab. structure a).
  oracle: {
    order: ["dinov2", "dinov3", "vggt", "lingbot"],
    rows: [
      { label: "Vanilla",      values: [57.2, 56.5, 54.8, 59.1] },
      { label: "Class oracle", values: [58.9, 58.4, 57.4, 61.0] },
      { label: "Box oracle",   values: [80.8, 79.3, 74.1, 79.5] }
    ]
  },

  // Frozen-representation probes (Tab. structure b-d). Higher is better everywhere.
  probes: {
    order: ["dinov2", "dinov3", "vggt", "lingbot"],
    groups: [
      { title: "Localization", items: [
        { label: "Box refinement", unit: "IoU",      values: [0.690, 0.690, 0.685, 0.702] },
        { label: "Object token",   unit: "mask IoU", values: [0.399, 0.427, 0.364, 0.431] }
      ]},
      { title: "Geometric embedding", items: [
        { label: "Boundary query",           unit: "AUROC", values: [0.897, 0.902, 0.909, 0.931] },
        { label: "Object token at the edge", unit: "AUROC", values: [0.678, 0.700, 0.651, 0.706] },
        { label: "Decoder attention on edge", unit: "share", values: [0.539, 0.562, 0.516, 0.601] }
      ]},
      { title: "Cross-dataset similarity", items: [
        { label: "Same-class token similarity", unit: "AUROC",  values: [0.862, 0.857, 0.696, 0.875] },
        { label: "Similarity saliency",         unit: "cosine", values: [0.289, 0.295, 0.143, 0.441] }
      ]}
    ]
  },

  // Mixed-dataset training, AP on each test set (Tab. main).
  main: {
    columns: ["AP", "AP50", "AP75", "CLCXray", "DvXray", "SIXray", "HiXray", "PIDray", "PIXray"],
    rows: [
      { name: "LingBot (frozen)", values: [61.8, 82.3, 67.5, 58.4, 61.7, 59.6, 45.0, 67.6, 78.7] },
      { name: "RT-DETR*",         values: [63.0, 81.3, 68.9, 58.0, 66.4, 57.5, 48.1, 65.0, 83.3], note: "trained end to end" },
      { name: "LIM",              values: [60.1, 81.2, 65.7, 58.5, 58.6, 58.2, 44.5, 65.9, 74.9] },
      { name: "SDANet",           values: [62.6, 82.9, 68.7, 60.6, 62.7, 60.6, 45.1, 68.1, 78.5] },
      { name: "AO-DETR",          values: [61.4, 83.0, 66.9, 60.2, 60.2, 56.5, 44.9, 69.2, 77.3] },
      { name: "GeoRay",           values: [66.2, 84.2, 73.5, 59.1, 68.0, 64.6, 50.7, 71.9, 83.1], ours: true }
    ],
    // Gain of GeoRay over frozen LingBot as printed in the paper (from unrounded values).
    gain: [4.4, 1.9, 6.0, 0.7, 6.3, 5.0, 5.7, 4.4, 4.4]
  },

  ablation: [
    { name: "LingBot",  sub: "frozen",          ap: 61.8, ap75: 67.5 },
    { name: "+ XSA",    sub: "semantic adaptation only", ap: 63.9, ap75: 70.8 },
    { name: "+ ESR",    sub: "edge re-injection only",   ap: 64.6, ap75: 70.7 },
    { name: "GeoRay",   sub: "XSA + ESR",       ap: 66.2, ap75: 73.5, ours: true }
  ],

  // mAP change of the trained detector (Tab. ablation, last column).
  interventions: [
    { name: "Gates set to their mean",  delta: -10.8 },
    { name: "Re-injection off",         delta: -11.4 },
    { name: "Gates shuffled spatially", delta: -13.7 },
    { name: "Pyramid path off",         delta: -24.2 }
  ],

  astra: [
    { name: "Astra, images only",      ap: 29.6, ap50: 42.5, ap75: 31.3 },
    { name: "Astra + GeoRay (tool)",    ap: 68.8, ap50: 87.3, ap75: 75.7, ours: true }
  ],

  // Panels rendered at 1200 px from the source data of the paper figures (see README).
  // values[row][model]: number shown next to the model name.
  panels: {
    hero: {
      dir: "assets/panels/hero", refs: [], models: ["scan", "edges", "detect"], rows: ["SIXray test scan"], refLabel: {}
    },
    edges: {
      dir: "assets/panels/edges",
      refs: ["input"],
      models: ["b6", "b12", "b18", "b24", "fused"],
      rows: ["Knife", "Pliers & wrench", "Wrench & dart", "Bottle"],
      refLabel: { input: "Input + GT" }
    },
    energy: {
      dir: "assets/panels/energy",
      refs: ["input"],
      models: ["dinov2", "dinov3", "vggt", "lingbot"],
      rows: ["PIDray", "PIXray", "CLCXray", "DvXray", "SIXray", "HiXray"],
      refLabel: { input: "Input X-ray" }
    },
    cross: {
      dir: "assets/panels/cross",
      refs: ["query", "input"],
      models: ["dinov2", "dinov3", "vggt", "lingbot", "xsa", "esr", "georay"],
      rows: ["Wrench", "Battery", "Liquid container", "Hammer", "Knife", "Powerbank"],
      refLabel: { query: "Query (dataset A)", input: "Target (dataset B)" }
    },
    detect: {
      dir: "assets/panels/detect",
      refs: ["input"],
      models: ["dinov2", "dinov3", "vggt", "lingbot", "xsa", "esr", "georay"],
      rows: ["Liquid containers", "Wrench", "Pliers", "Laptop & tablet", "Pliers, occluded", "Hammer, knife & dart"],
      valueLabel: "mean IoU",
      values: [[0.32,0.32,0.37,0.48,0.57,0.78,0.84],[0.46,0.76,0.00,0.86,0.89,0.90,0.96],[0.37,0.42,0.38,0.69,0.83,0.80,0.88],
               [0.43,0.39,0.41,0.42,0.84,0.84,0.91],[0.00,0.00,0.00,0.72,0.78,0.90,0.94],[0.54,0.60,0.56,0.60,0.59,0.85,0.90]],
      refLabel: { input: "Input + GT" }
    },
    query: {
      dir: "assets/panels/query",
      refs: ["input"],
      models: ["dinov2", "dinov3", "vggt", "lingbot", "xsa", "esr", "georay"],
      rows: ["Scan 1", "Scan 2", "Scan 3", "Scan 4"],
      valueLabel: "object vs. surroundings",
      values: [[0.41,0.34,0.17,0.34,0.51,0.49,0.67],[0.53,0.42,0.22,0.42,0.55,0.61,0.73],
               [0.46,0.52,0.40,0.56,0.58,0.57,0.71],[0.09,0.23,0.15,0.08,0.27,0.24,0.51]],
      refLabel: { input: "Input + GT" }
    }
  }
};
