// Selected, precomputed examples. No network or model runtime required.
const motionExamples = [
  {"id": 175, "source": "RT-1", "target": "RT-1", "start": 0.0},
  {"id": 634, "source": "RT-1", "target": "OXE", "start": 4.25},
  {"id": 665, "source": "Jaco Play", "target": "RoboTurk", "start": 8.5},
  {"id": 95, "source": "nuScenes", "target": "nuScenes", "start": 12.75},
  {"id": 59, "source": "nuScenes", "target": "nuScenes", "start": 17.0},
  {"id": 1148, "source": "SCAND", "target": "RECON", "start": 21.25},
  {"id": 929, "source": "Go Stanford", "target": "RECON", "start": 25.5},
  {"id": 934, "source": "Go Stanford", "target": "RECON", "start": 29.75},
  {"id": 1204, "source": "SCAND", "target": "RECON", "start": 34.0},
  {"id": 225, "source": "Sekai", "target": "Sekai", "start": 38.25},
  {"id": 1382, "source": "Clustertruck", "target": "Sekai (game)", "start": 42.5},
  {"id": 1519, "source": "Sekai (game)", "target": "Genshin Impact", "start": 46.75},
];

const attentionExamples = [
  {"id": "x02", "source": "LIBERO-Spatial", "frames": [84, 89, 94]},
  {"id": "x09", "source": "LIBERO-10", "frames": [25, 30, 35]},
  {"id": "x12", "source": "MetaWorld", "frames": [2, 42, 82]},
  {"id": "x14", "source": "MetaWorld", "frames": [7, 47, 87]},
  {"id": "x15", "source": "RoboCasa365", "frames": [85, 95, 105]},
  {"id": "x17", "source": "RoboCasa365", "frames": [24, 34, 44]},
];

// Technical report, Table 6. Each triplet is PSNR (dB), SSIM, LPIPS.
// Strings retain the precision reported by the respective studies.
const predictionResults = [
  {name: "Wan + OpenLAM", "RT-1": ["19.40", "0.737", "0.232"], nuScenes: ["21.00", "0.589", "0.310"]},
  {name: "OLaF",          "RT-1": ["18.78", "0.785", "0.321"],   nuScenes: ["15.92", "0.601", "0.525"]},
  {name: "OneLA",         "RT-1": ["17.78", "0.771", "0.338"],   nuScenes: ["16.13", "0.625", "0.533"]},
  {name: "DiLA",          "RT-1": ["17.28", "0.734", "0.370"],   nuScenes: ["15.49", "0.604", "0.538"]},
  {name: "AdaWorld",      "RT-1": ["17.16", "0.743", "0.367"],   nuScenes: ["10.08", "0.208", "0.801"]},
];
