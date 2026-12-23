# Model Card, Scientific Methodology & Evaluation Report

## 1. Scientific Ideology & Design Principles

Conventional wildlife classifiers rely on closed-set softmax argmax over fixed label lists. In real forest ecosystems (such as the Nilgiris / Western Ghats), this causes dangerous failure modes: unfamiliar species are forced into known labels, wind/rain triggers false detections, and RGB models are misapplied to thermal or night-vision imagery.

**Beyond the Canopy** solves this through five architectural principles:

1. **Modality-Specific Foundation Models (Zero Fabricated Labels)**:
   - **Vision**: `YOLOv8n` multi-animal detector crops each animal before **BioCLIP** (`hf-hub:imageomics/bioclip`, pretrained on TreeOfLife-10M) classifies across 94 curated Western Ghats + global wildlife taxa and explicit non-animal background classes (`Empty Forest Background`, `Trees Leaves and Foliage`, `Rocks Soil or Water`, `Human or Vehicle`).
   - **Bioacoustics**: **PANNs CNN14** (pretrained on AudioSet 527 classes, 2048-dim deep audio embeddings) + optional **BirdNET Analyzer** (6,000+ avian/wildlife species) + **Librosa** & **`scikit-maad`** ecoacoustic biodiversity indices (Acoustic Complexity Index, Temporal Entropy).
   - **Thermal & NIR**: Dedicated `ThermalVisionAdapter` preserves 16-bit radiometric arrays and detects thermal hotspots without ever falsely applying RGB classifiers.
   - **Ultrasonic & Active Sonar**: Ultrasonic audio (`>=96 kHz`) preserves its native sample rate; active sonar/ranging devices are recorded strictly as distance telemetry, never as animal vocalizations.

2. **Open-Set Recognition & Statistical Novelty Detection**:
   - **Visual Open-Set Rejection**: Combines calibrated softmax probability, raw cosine similarity (`max_sim`), top-1 vs top-2 margin, and normalized Shannon entropy:
     $$H_{\text{norm}}(p) = -\frac{\sum_{i=1}^{K} p_i \log(p_i)}{\log K}$$
   - **Embedding-Space OOD Scoring**: Stores normalized embeddings in a **FAISS (`IndexFlatIP`)** SQLite-backed vector store and computes statistical outlier percentiles via **PyOD ECOD** (Empirical-Cumulative-Distribution-based Outlier Detection) plus multi-model disagreement.
   - **Scientific Discipline**: Unfamiliar observations are routed to the **Unknown Species Research Centre** (`NEW → AUTOMATICALLY_ANALYSED → GROUPED_INTO_CLUSTER → REQUIRES_HUMAN_REVIEW → REFERENCE_COMPARISON → EXPERT_INVESTIGATION → RESOLVED / STILL_UNIDENTIFIED`) and are never automatically badged as newly discovered species.

3. **Unsupervised Pattern Discovery**:
   - **HDBSCAN** (with cosine agglomerative fallback for small 2–4 observation batches) discovers recurring unfamiliar biological clusters, projected to 2D via **UMAP** for interactive exploration.

4. **Modality-Aware Evidence Fusion (5 Separate Scores)**:
   - Observations are linked strictly by explicit `recording_group_id` or configurable timestamp (`BTC_FUSION_TIME_TOLERANCE_SEC`) + Haversine geographic distance (`BTC_FUSION_DISTANCE_TOLERANCE_M`) tolerances.
   - Outputs five unmerged scores: `model_confidence`, `novelty`, `data_quality`, `evidence_agreement`, and `ecological_consistency`.

5. **Leakage-Free Evaluation**:
   - `beyond_the_canopy/intelligence/evaluation.py` implements group-aware train/val/test splitting (`GroupShuffleSplit` by recording/station/camera sequence), Macro F1, Top-k accuracy, Expected Calibration Error (ECE), and held-out unknown-class AUROC / FPR / FNR.

---

## 2. OOTY HACKS 2026 — Mission 02 Rubric Alignment

| Evaluation Criterion | Implementation in Beyond the Canopy |
|---|---|
| **Accuracy of known species recognition** | BioCLIP (TreeOfLife-10M) + YOLOv8n multi-animal crop classification (Vision); PANNs CNN14 + BirdNET Analyzer (Audio); GPU-accelerated with CPU fallback. |
| **Effectiveness of unknown species detection** | Open-set entropy + cosine margin + FAISS nearest-neighbor distance + PyOD ECOD statistical OOD + Unknown Species Research Centre 7-stage lifecycle. |
| **Multimodal data integration** | `beyond_the_canopy/intelligence/fusion.py` matches audio, image, thermal, and sensor evidence via time/location/group tolerances and detects cross-modal conflicts. |
| **Noise resilience & uncertainty handling** | Explicit non-animal background classes in BioCLIP, AudioSet environmental noise classes (wind/rain/thunder/vehicle/speech) in PANNs CNN14, `scikit-maad` ACI/SNR, and image blur/obstruction quality scoring. |
| **Quality of biological pattern clustering** | 512-dim BioCLIP & 2048-dim PANNs embeddings indexed in FAISS, clustered with HDBSCAN, and projected in 2D with UMAP. |
| **Explainability & scientific reasoning** | Bounding-box overlays, Top-5 candidate tables, 8×8 visual saliency grid + Captum support, STFT spectrograms with vocalization intervals, 5 unmerged evidence scores, and full `data_provenance` attribution ledger. |
| **Overall functionality & innovation** | 15-section Editorial Field Monograph UI, true offline mode, universal format-agnostic CLI evaluator (`evaluate_dataset.py`), hardware-aware sensor framework, sensitive-species coordinate masking, and approval-gated Adaption Labs active learning. |
