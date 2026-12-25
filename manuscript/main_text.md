# Abstract

Consumer sensors for cognitive fatigue monitoring change in quality during use, as when an EEG headset loses contact. We present the Contact-Aware Fusion Transformer (CAFT), which fuses EEG, facial and task-performance signals through a gate that receives recording-quality indicators and is trained with real device-flagged poor recordings. On three corpora the headset contact indicator tracked raw EEG quality at every electrode (54 of 55 CogBeacon sessions, 29 of 35 FatigueSet sessions, 128 of 128 UNIVERSE recordings), and on two of them intermediate contact raised band powers 1.2- to 5.4-fold. On CogBeacon, CAFT predicted upcoming self-reported fatigue events in held-out participants with ROC-AUC 0.731, above the best published value for this design (0.707) and level with a refitted task-feature forest (0.726). On a fixed bank of real poor-quality rounds it held 0.717, against 0.696 with standard training (+0.020; 95% CI 0.008 to 0.035; Holm-adjusted p < 0.001), and gated fusion exceeded concatenation fusion by +0.026. The gain replicated with the original facial indicator, a second seed set and five further degradation families. On UNIVERSE, where EEG identifies the task, the contact-aware gate with such training held 0.791 against 0.542 for a standard network, and real poor-contact replacements exceeded electrode dropout and random windows. On the full stream (6,202 windows), CAFT ranked those one round before a report with ROC-AUC 0.725 and PR-AUC 3.7 times the base rate (uncalibrated scores); alerts preceded 13% of reports. The robustness came from training on degraded channels and from the gate; indicator inputs added little.

**Keywords:** cognitive fatigue; signal quality indicator; degraded measurements; consumer EEG; contact-aware fusion; multimodal fusion

# 1. Introduction

Cognitive fatigue degrades sustained performance, and recognizing it during a task would allow workload to be adjusted before errors accumulate \[1,2\]. Structured instruments such as the Psychomotor Vigilance Task and the NASA Task Load Index measure fatigue and workload outside the task \[3,4\], while physiological and behavioral signals recorded during the task offer continuous indicators \[5--7\]. Digital health applications take this monitoring out of the laboratory: a person at home or at work wears a consumer EEG headband, sits in front of a webcam and performs a task, with no technician present. Each sensor channel in such a system is a measurement whose quality depends on electrode contact, on motion and on whether the camera sees the face. Consumer devices report indicators of this quality alongside the signal, and a monitoring system has to establish what those indicators mean and remain valid when the measurement quality falls.

Seen as a measurement problem, a consumer fatigue monitor has two layers. The first is the sensor and its own quality indicator: an electrode contact score or a face-detection rate is itself a measurement, and before it can be trusted to flag degraded data its relation to the quality of the signal has to be established against a reference, across electrodes, devices and settings of use. The second is the inference model that turns the signals into a prediction: its performance is a property of the whole measurement chain, and it has to be stated under the conditions in which the chain will operate, including reduced contact. Most fatigue and workload studies report the second layer on curated recordings and take the first for granted.

A multimodal model trained on clean recordings receives degraded channels at the moment it is used, and a fusion layer that trusts every channel equally passes the degradation to its output. Robustness to a degraded channel is therefore a requirement of the application, and it has to be measured: a model that scores well on clean held-out data can depend on one channel and fail when that channel degrades.

Two mechanisms could provide the robustness. The first is architectural: gated fusion computes a weight for each modality from the inputs \[8,9\], and a gate that also receives the device quality indicators, a contact score for the headset and a face-detection rate for the camera, could down-weight a degraded channel. The second is a matter of training: a model that sees degraded channels during training, as in modality dropout \[10\], can learn representations that do not rely on any single channel \[11\]. The Contact-Aware Fusion Transformer (CAFT) combines the two. Each modality is embedded per task round, a gate that receives the quality indicators weights the three tokens, a Transformer encoder combines the rounds \[12\], and training replaces one channel of a window by rounds that the devices recorded with poor quality, or by noise. The experiments separate the contributions of the gate, of the indicators and of the training.

We evaluate the model on the CogBeacon corpus \[13\] under a matched lead-one design, which ends every input window one round before an in-task fatigue report, draws controls from the same session and validates on held-out participants \[14,15\]. Two further corpora with the same consumer headset, FatigueSet and UNIVERSE \[16\], test the contact indicator itself, and UNIVERSE, on which the EEG identifies the task being performed, tests contact-aware training where the degraded channel carries the signal. The study addresses three research questions, ordered from the measurement to the model:

-   **RQ1.** Does the device-reported contact score measure EEG signal quality? H1: within sessions, a poorer contact score goes with larger raw EEG variability.

-   **RQ2.** Does degradation training with real device-flagged recordings preserve discrimination when a channel degrades? H2: on a fixed test bank of real poor-quality rounds, CAFT exceeds the same model with standard training, concatenation fusion with the same training, and CAFT without quality inputs (three Holm-adjusted contrasts).

-   **RQ3.** Do the rounds with the highest attention drive the prediction? H3: masking the most-attended rounds changes predictions more than masking random rounds, at the participant level and with the final round excluded.

The contributions are:

-   A per-electrode validation of a consumer headset's contact indicator on three corpora, with its effect on band-power features.

-   Degradation training with real device-flagged recordings, whose robustness gain over standard training holds on a fixed test bank, with corrected facial quality, on a second seed set and on a second corpus, where real recordings exceed electrode dropout and random windows.

-   A participant-independent robustness benchmark with a shared bank of real poor-quality rounds, Holm-adjusted confirmatory tests and released predictions.

-   A full-stream evaluation of fatigue-report prediction with calibration, alert rates and horizon-specific outcomes.

Section 2 reviews related work, Section 3 describes CAFT and its training, Section 4 gives the datasets, design and analyses, Section 5 reports the results from the measurement to the model, and Sections 6 and 7 discuss them and conclude.

# 2. Related Work

## 2.1. Indicators of Cognitive Fatigue

EEG spectral power, particularly frontal theta and parietal alpha, varies with sustained cognitive effort \[5,17\], and reviews of pilots and drivers report EEG, ocular and behavioral correlates of workload, fatigue and drowsiness \[6\]. Task-performance measures such as response time and error rate change with time on task and are inexpensive to record \[7\]. Each indicator is affected by factors other than fatigue: EEG by electrode contact and movement artifacts, facial measures by head pose and lighting, and task measures by learning and difficulty \[2\]. Contact is a practical concern for consumer headsets: a comparison of four consumer EEG devices with a research-grade system in 30 participants found comparable alpha-rhythm measures across devices, while the Muse 2 needed the most re-recordings and exclusions, which the authors attributed to electrode contact varying with head shape \[18\]. These influences differ between channels, which is the argument for combining them and also the reason a combined model inherits several sources of degradation.

## 2.2. Multimodal Fusion and Gating

Multimodal learning combines inputs early (feature concatenation), late (decision averaging) or at intermediate representations \[9\]. Gated multimodal units compute input-dependent weights for each modality representation \[8\], and attention-based fusion has been applied to driver workload \[19\] and mixed-reality cognitive load \[20\]. FatigueNet combines graph neural networks and a Transformer for multimodal fatigue detection \[21\], and gcForest and explainable tree models have been used for fatigue and drowsiness from fused features \[22,23\]. For driver fatigue, MMA-Net fuses frontal EEG, electrodermal activity and photoplethysmography with learned attention weights and reports a best accuracy of 82.14% under leave-one-subject-out validation \[24\], and TMU-Net weights EEG and electrooculogram features by the predictive uncertainty of each modality, with an RMSE of 0.151 for PERCLOS on SEED-VIG across 23 subjects \[25\]. On small tabular problems, tree ensembles remain strong competitors of deep networks \[26\], so a neural fusion model has to be compared with them on the same data.

A second line of work makes the fusion weights depend on the quality of each input. A survey of multimodal fusion on low-quality data separates noisy, incomplete, imbalanced and quality-varying modalities, the last being the case in which the quality of a modality changes from one sample to the next \[27\]. In EEG-based emotion recognition, cross-modal credibility modelling assesses each physiological modality through intra- and inter-modality reconstruction and sequential pattern consistency \[28\]. SGMT gates speech, facial and biosignal tokens with weights computed from signal-derived cues, namely the fraction of valid face detections, audio spectral flatness and biosignal dynamic range, and probes the gate with occluded and masked inputs \[29\]. For cognitive load, CogMoE routes EEG, ECG, electrodermal and gaze features to experts according to a quality score computed from each signal (signal-to-noise ratio, missingness and autocorrelation) and reports 94.52% accuracy on CL-Drive under segment-wise 10-fold cross-validation \[30\].

CAFT differs from these models in where its quality information comes from and how it is used. SGMT and CogMoE estimate quality from the signal at inference time and let the estimate steer the fusion; their robustness is probed with synthetic occlusion, masking or noise. CAFT takes the indicator that the device already reports, first validates it as a measurement against the raw waveform, and uses it to select real degraded recordings for training. The benchmark then replaces a channel by such recordings at test time and asks separately whether the gate, the indicators at inference or the training supplies the robustness. Table 1 summarizes the related studies. None evaluates discrimination when a channel is replaced by real poor-quality recordings, and none validates a device-reported quality indicator.

**Table 1.** Related multimodal fatigue, workload and emotion studies. Results are those reported by each study under its own data and validation scheme.

| **Study**               | **Data**                    | **Inputs**                             | **Model / fusion**                                     | **Reported result**                 | **Degraded-channel test**                |
|------------|-----------|------------|-------------|-------------|------------|
| Borghini et al. \[17\]  | Simulated driving           | EEG                                    | Spectral indices                                       | Fatigue-related EEG changes         | No                                       |
| Yang et al. \[19\]      | Driving                     | Physiological, eye, vehicle            | Attention-based fusion                                 | Workload recognition                | No                                       |
| Hou et al. \[20\]       | Mixed reality tasks         | Multimodal sensors                     | Feature fusion                                         | Cognitive-load classes              | No                                       |
| Zhou et al. \[22\]      | DROZY                       | EEG, ECG                               | Bayes-gcForest                                         | Accuracy 95.71%                     | No                                       |
| Hasan et al. \[23\]     | Psychomotor vigilance task  | Multimodal                             | Explainable ML                                         | Accuracy 80.10%                     | No                                       |
| Zendehbad et al. \[21\] | Multimodal physiological    | Multimodal                             | GNN + Transformer                                      | Fatigue classes                     | No                                       |
| Guo et al. \[24\]       | Simulated driving           | Frontal EEG, EDA, PPG                  | Attention fusion                                       | Accuracy 82.14%                     | No                                       |
| Zhang et al. \[25\]     | SEED-VIG                    | EEG, EOG                               | Transformer, uncertainty-weighted gate                 | RMSE 0.151                          | No                                       |
| Ahn et al. \[29\]       | KEMDy20, K-EmoCon           | Speech, facial, biosignals             | Quality-aware gated Transformer                        | Arousal UAR 68.4%, 62.9%            | Occlusion and masking probes of the gate |
| Shah et al. \[30\]      | CL-Drive, ADABase           | EEG, ECG, EDA, gaze                    | Quality-guided mixture of experts                      | Accuracy 94.52% (CL-Drive)          | Noise and masking probes of the routing  |
| **This study**          | CogBeacon, matched lead-one | EEG, facial, task + quality indicators | CAFT: gated tokens + Transformer, degradation training | ROC-AUC 0.731 clean, 0.717 with real degraded rounds | Yes, real device-flagged rounds |

## 2.3. Signal Quality Assessment in Biosignal Measurement

In instrumentation and measurement, the quality of a biosignal recording is treated as a quantity to be assessed alongside the signal. For EEG, the electrode-skin impedance is the classical reference: high electrode impedance was shown to degrade data quality and statistical significance in event-related potential recordings \[31\]. Mobile and gel-free EEG devices have been compared on signal-quality criteria \[32\], and consumer-grade equipment for wearable brain-computer interfaces has been characterized metrologically \[33\]. Where no impedance measurement is available, quality is estimated from the signal itself: single-channel EEG segments from wearable devices have been assigned to quality levels from signal features \[34\], and for the electrocardiogram and the photoplethysmogram, signal quality indices have been derived and fused to decide whether a recording is acceptable for monitoring \[35,36\]. The present work extends this body of knowledge in three directions. It validates the quality indicator that a consumer headset reports with every sample against the raw waveform, per electrode, on three corpora and in everyday use (Section 5.1). It quantifies the displacement that reduced contact produces in the band-power features used by downstream models, already at the intermediate contact level (Section 5.2). And it evaluates a multimodal inference model as part of the measurement chain, with channels replaced by recordings that the device itself flagged as poor (Sections 5.4 to 5.6).

## 2.4. Robustness to Missing and Degraded Modalities

A model trained on complete inputs can fail when one input is absent or corrupted. Modality dropout removes whole modalities at random during training so that the network learns to predict from the remaining ones \[10\], and multimodal Transformers have been shown to be sensitive to a missing modality, with the best fusion strategy depending on the dataset \[11\]. Robustness of this kind is assessed on inputs corrupted in a controlled way and reported separately from performance on clean inputs \[37\]. Two aspects of consumer sensing are not covered by dropping a modality. A degraded channel is present and wrong: an EEG round recorded with poor contact carries large artifacts where a missing channel would carry zeros. And the devices report when this happens, so the corruption can be drawn from real poor-quality recordings and paired with the indicator that accompanies it. Synthetic corruption, by contrast, has to assume a model of the artifact. Gaussian replacement gives every standardized feature the same distribution, whereas poor electrode contact raises low-frequency power far more than high-frequency power and drives a share of the samples to the limits of the converter (Sections 5.1 and 5.2), so the corrupted feature vector has a structure that independent noise does not reproduce. Whether this difference matters for robustness is an empirical question, which the comparison of training schemes in Section 5.5 addresses on the same architecture, folds and seeds.

## 2.5. Evaluation with In-Task Reports and Faithfulness of Attention

When labels come from reports made during the task, the act of reporting can appear in the inputs, sessions differ in report timing, and windows from one participant are correlated \[14,15,38\]. A matched lead-one design addresses these by ending every case window one round before the report, drawing controls from the same session and validating on held-out participants. Attention weights are often displayed as explanations, but whether they identify inputs that drive the output must be tested \[39--41\]. In sequence classifiers that read the final position, high attention on the final round can coincide with its direct path to the classifier, which inflates apparent faithfulness, so the test here is run with and without the final round eligible for masking and across training seeds.

# 3. CAFT Model

Figure 1 shows the model. A window contains T = 10 consecutive task rounds; for each round t the inputs are the feature vectors of three modalities and a vector of recording-quality indicators. The output is the probability that a fatigue report follows the window.

![](media/media/rId28.png){width="6.2in"}

**Figure 1.** CAFT: modality tokens, contact-aware gated fusion, Transformer encoder and degradation training.

## 3.1. Modality Tokens and Contact-Aware Gated Fusion

Let x~m,t~ be the feature vector of modality m ∈ {e, p, f} (EEG, task performance, facial movement) in round t. Each modality is embedded into a token of width d = 64:

$h_{m,t}\  = \ LayerNorm\left( GELU\left( W_{m}x_{m,t}\  + \ b_{m} \right) \right)$ (1)

The vector q~t~ holds three recording-quality indicators for round t: the mean and standard deviation of the headset contact score and the share of webcam frames with a detected face. The gate computes three non-negative weights that sum to one, and the fused token is their weighted sum:

$a_{t}\  = \ softmax\left( U\ \lbrack h_{e,t};\ h_{p,t};\ h_{f,t};\ q_{t}\rbrack\  + \ c \right)$ (2)

$z_{t}\  = \ \sum_{m}^{}{a_{t,m}h_{m,t}}$ (3)

The concatenation ablation replaces Equations (2) and (3) by a linear map of the concatenated tokens:

$z_{t}\  = \ W\ \lbrack h_{e,t};\ h_{p,t};\ h_{f,t}\rbrack$ (4)

## 3.2. Temporal Encoder, Output and Attention Read-Out

Sinusoidal positions are added to the fused tokens \[12\]:

${PE}_{(t,2i)}\  = \ sin\left( \frac{t}{10000^{2i/d}} \right),\ \ \ {PE}_{(t,2i + 1)}\  = \ cos\left( \frac{t}{10000^{2i/d}} \right)$ (5)

The sequence Z = \[z~1~ + PE~1~, ..., z~T~ + PE~T~\] passes through L = 2 post-norm encoder layers with h = 4 heads, each applying multi-head self-attention and a feed-forward network with residual connections and layer normalization \[12,42,43\]:

$Attention(Q,\ K,\ V)\  = \ softmax\left( \frac{QK^{\top}}{\sqrt{d_{k}}} \right)\ V$ (6)

$A_{l}\  = \ LayerNorm\left( H_{l - 1}\  + \ MultiHead\left( H_{l - 1} \right) \right),\ \ \ H_{l}\  = \ LayerNorm\left( A_{l}\  + \ FFN\left( A_{l} \right) \right)$ (7)

The feed-forward network has width 128 and a GELU activation; dropout of 0.1 is applied to the attention weights and after each sub-layer \[44\]. The final hidden state h~T~ is mapped to two logits and a softmax gives the case probability. Training minimizes class-weighted cross-entropy, where the positive weight w~1~ = (1 − π)/π compensates for the case proportion π of the training fold and w~0~ = 1:

$\mathcal{L}\  = \  - \ \frac{\sum_{i}^{}{w_{y_{i}}\ log\ p_{i,y_{i}}}}{\sum_{i}^{}w_{y_{i}}}$ (8)

For the attention test, the final-position attention of the last layer is averaged over heads:

$\alpha_{t}\  = \ \frac{1}{h}\sum_{j = 1}^{h}A_{T,t}^{(L,j)}$ (9)

## 3.3. Degradation Training with Real Device-Flagged Recordings

During training, each window is degraded with probability 0.5. One modality m\* is chosen (EEG or facial movement, the two with a recording-quality indicator), a fraction r ∈ {0.25, 0.5, 0.75, 1.0} of the ten rounds is selected uniformly, and the features of m\* in the selected rounds are replaced:

${\widetilde{x}}_{m^{*},t}\  = \ \left( 1 - s_{t} \right)\ x_{m^{*},t}\  + \ s_{t}\ u_{t},\ \ \ s_{t} \in \{ 0,1\}$ (10)

where s~t~ marks the selected rounds. The replacement u~t~ is of two types, chosen with equal probability. A real replacement is the feature vector of a round recorded with poor quality by a training participant of the same fold: for EEG, a round whose session-normalized contact score lies in the worst decile; for facial movement, a round whose session-normalized face-detection share lies in the lowest decile. A synthetic replacement is Gaussian noise with standard deviation 3 in z-units. In both cases the quality indicators of the replaced rounds are set to describe the replacement, either the real round's own indicators or the poor-quality percentile of the training fold, so the indicators remain truthful. Early stopping and the decision cutoff use the clean validation windows. Algorithm 1 gives the procedure for one training window.

**Algorithm 1.** Degradation training with real device-flagged recordings (one training window).

1.  Input: window features x~m,t~ and indicators q~t~ for t = 1, ..., 10; poor-quality pools P~EEG~ and P~facial~ built from the training participants of the fold.

2.  With probability 0.5 return the window unchanged.

3.  Draw m\* from {EEG, facial}, r from {0.25, 0.5, 0.75, 1.0} and the replacement type from {real, synthetic}, each uniformly.

4.  Select 10r rounds uniformly without replacement.

5.  For each selected round t: if the type is real, draw u~t~ from the pool of m\*; otherwise draw u~t~ from a Gaussian with standard deviation 3. Set the features of m\* in round t to u~t~.

6.  Set the indicators of m\* in q~t~ to those of u~t~ (real) or to the poor-quality percentile of the training fold (synthetic).

7.  Return the degraded window and its indicators.

# 4. Methods

## 4.1. Datasets

CogBeacon records EEG from a four-channel Muse headset, 68 facial landmarks from webcam frames at 2 frames per second, Wisconsin Card Sorting Test (WCST) performance and a cumulative fatigue button in every task round \[13\]. The distributed release contains 77 sessions under 20 participant identifiers; parsing the raw files gave 6,972 rounds, with 76 sessions aligning exactly and one session losing a single unmatched round. FatigueSet \[45\] records a Muse S headset with a fit indicator per electrode (1 = good, 2 = medium, 4 = bad) at 10 Hz and the raw EEG at 256 Hz, in 36 sessions of 12 participants, of which 35 contain the raw waveform. UNIVERSE \[16\] records 24 participants wearing a Muse S headset with the same per-electrode indicator and raw EEG at 256 Hz, in 46 laboratory sessions of cognitive-load tasks and 83 everyday-life recordings, 189 h in total. FatigueSet and UNIVERSE were used for the indicator analyses; UNIVERSE also served the substitution benchmark of Section 4.7. Neither met a pre-specified feasibility threshold for a fatigue benchmark: on held-out participants, easy and hard tasks were separated with a ROC-AUC of 0.550 (95% CI 0.517 to 0.582) on UNIVERSE against a required 0.60, and the block after the fatigue-inducing task was separated from the baseline block with 0.585 (0.540 to 0.635) on FatigueSet against a required 0.65 (Supplementary Section S1).

## 4.2. Features, Quality Indicators and Preprocessing

Table 2 lists the per-round features. A facial frame was counted as invalid when all its landmark coordinates were zero or not finite (16.4% of frames); facial displacement was computed between consecutive valid frames, and the share of valid frames is the facial quality indicator. The two indicators differ in origin: the contact score is reported by the headset, and the facial indicator is derived from the output of the landmark detector. Recordings that either indicator marks as poor are called device-flagged. Within sessions this share is unrelated to round duration (median ρ = −0.09), whereas the raw frame count follows it (ρ = 0.84). An earlier configuration used the frame count as the facial indicator; it is reported as a sensitivity analysis (Section 5.5). All four streams were aligned on the WCST round index. Each feature was scaled by an expanding z-score within its session, so that round t uses only rounds 1 to t of the same session; remaining missing values were set to zero, the running session mean. No session was excluded and no artifact filter was applied, so that recording-quality variation remains in the data.

**Table 2.** Per-round features and quality indicators.

| **Group**                 | **Features**                                                                                                                                                                                                                                        | **Count** | **Source**           |
|-------------|---------------------------------------|-------|---------------|
| EEG                       | Mean and SD per round of the absolute and relative band powers and band session scores (delta, theta, alpha, beta, gamma), the signal-quality indicator (1 = optimal to 4 = very poor), one further undocumented headset stream, and the raw signal | 36        | Muse summary streams |
| Task performance          | Question, level, score, response, persistence, time, correct, non-perseverative and perseverative errors                                                                                                                                            | 9         | WCST log             |
| Facial movement           | Mean and SD of landmark displacement between consecutive valid frames; share of valid frames                                                                                                                                                       | 3         | 68 landmarks, 2 fps  |
| Quality q~t~ (gate input) | Contact score mean and SD; share of valid facial frames                                                                                                                                                                                             | 3         | Subset of the above  |
| Label source              | Cumulative fatigue-button count (never a model input)                                                                                                                                                                                               | ---       | Self-report file     |

## 4.3. Evaluation Design and Statistical Analysis

The evaluation design is adapted from the matched lead-one design of \[46\] (Figure 2a). A fatigue report is a round in which the cumulative count rises. A case window comprises the ten rounds that end one round before a report, so the reporting act lies outside the input. Three control windows per case are drawn from the same session: the final round of a control lies at least five rounds from every report and at most thirty rounds from the report of its case, no report falls inside the window, controls are taken nearest to the case window, alternating between the later and the earlier side, and no window serves as a control twice. The design yielded 68 cases and 204 controls from 34 sessions of 15 participants; 120 controls end after their case and 84 before it (mean offset +5.39 rounds). Five participants contributed no report that satisfied the design and enter only the full-stream evaluation (Section 4.8).

Validation is leave-one-participant-out (Figure 2b). Within each fold, three of the 14 training participants form a validation set that determines early stopping, by validation loss, and the decision cutoff, by validation F1. Each neural model was trained with ten seeds (42--51) and the predicted probabilities were averaged; random forests used five seeds. Intervals are participant-cluster bootstrap intervals with 2,000 resamples \[47\], and model contrasts are paired over the same resamples. Metrological terms follow the International Vocabulary of Metrology \[48\]. The uncertainty of each estimate is evaluated statistically from the data, a Type A evaluation in the sense of the Guide to the Expression of Uncertainty in Measurement \[49\], and is expressed as a 95% interval; these intervals concern the performance estimates and the ratios between contact levels, as distinct from the measurement uncertainty of the sensor quantities themselves. A bootstrap p-value with no resample at or below zero is reported as below 0.001.

The analyses are labelled confirmatory or exploratory. The confirmatory tests are H1, the three H2 contrasts and H3 for one, two and three masked rounds; each was specified in a rule written before it was run; the H2 and donor families were specified at a later stage of the analysis, after earlier analyses of the same corpus. The rules are released with the code. The three H2 contrasts form one Holm-adjusted family with one-sided bootstrap p-values (the share of resamples with a difference of zero or less), and the three H3 tests another; a hypothesis is supported when its adjusted p is below 0.05. A second pre-specified family compared poor-contact training replacements with random and with good-contact replacements (Section 5.5). All other contrasts are exploratory and are reported with their intervals. Practical effect sizes are given as sensitivity at 80% specificity.

![](media/media/rId39.png){width="6.0in"}

**Figure 2.** Evaluation design: (a) case and control windows around a fatigue report; (b) leave-one-participant-out split.

## 4.4. Compared Models

The reference models are random forests \[50\] (500 trees, balanced class weights, minimum leaf size 2) and logistic regressions on window summaries (mean, standard deviation, last value and slope of each feature) for the feature sets all, task, facial and EEG plus facial; the all-feature forest was also fitted with degradation training, on the clean training windows plus one degraded copy of each. The neural models are CAFT; CAFT without quality inputs, in which the indicators are removed from the gate input and from the modality features; concatenation fusion with degradation training; and gated and concatenation fusion with standard training. Five training schemes on the gated architecture separate the source of robustness: the proposed scheme; modality dropout \[10\], in which one of the two sensor modalities is set to zero in the whole window with probability 0.5; Gaussian-noise replacement only; real poor-quality replacement only; and standard training. Two further variants change only the pool of real replacements, drawing them at random from all training rounds or from the best-contact decile (EEG) and highest face-detection decile (facial). All neural models share the settings in Table 3 and are trained with the AdamW optimizer \[51\]. Gradient-boosted trees and three sequence models (GRU, LSTM and a temporal convolutional network), each with and without degradation training, were compared in the frame-count configuration (Supplementary Table S4).

**Table 3.** Training settings shared by all neural models.

| **Setting**            | **Value**  | **Setting**   | **Value**                                               |
|-----------------|--------------|-------------|-----------------------------|
| Token width d          | 64         | Optimizer     | AdamW, learning rate 10^−3^, weight decay 10^−5^ \[51\] |
| Encoder layers / heads | 2 / 4      | Batch size    | 32                                                      |
| Feed-forward width     | 128 (GELU) | Epochs        | At most 60; patience 15 on validation loss              |
| Dropout                | 0.1        | Class weights | 1 and (1 − π)/π                                         |
| Window length          | 10 rounds  | Seeds         | 42--51, predictions averaged                            |

## 4.5. Degradation Benchmark

A fixed test bank was drawn once for each held-out participant from the other 14 participants and scored for every model and seed. EEG donor rounds were those with a raw mean contact level of 2.0 or more (the fold's top decile where fewer than 100 such rounds existed, which happened in one fold), and facial donor rounds the lowest decile of the face-detection share. In each held-out window one modality (EEG or facial movement) is replaced in 25%, 50%, 75% or 100% of the ten rounds by donor rounds, ten draws per condition, and window summaries for the reference models are recomputed from the degraded windows. The primary endpoint is the mean pooled ROC-AUC over the four degradation levels and both modalities with real replacements; the same conditions with Gaussian replacements (SD 3), each modality separately and the clean ROC-AUC are secondary. Five further families (joint, contiguous, absent channels, heavy-tailed noise, an independent donor pool) and corruption of the task channel were scored for CAFT, standard training and the task-feature forest (Supplementary Table S11), and for the further baselines in the frame-count configuration (Supplementary Table S4).

## 4.6. Contact Indicator Analyses

The contact score is a device-reported ordinal value, and the corpora contain no electrode-skin impedance; the analyses therefore characterize the indicator empirically, through its association with degradation of the raw waveform. To test whether it reflects signal quality (H1), we correlated, within each session, the per-round contact score (higher = poorer contact) with the per-round standard deviation of the raw EEG, and tested the session correlations with a Wilcoxon signed-rank test. Per electrode, contact values were classed as good (mean of 1.05 or less), intermediate (up to 2.5) and poor (above 2.5), and the signal-quality quantity was the standard deviation of the raw samples of an electrode within a round, or within 10 s windows on FatigueSet and UNIVERSE; ratios between levels carry participant-cluster bootstrap intervals. Three references computed from the raw waveform were compared with the indicator: the median absolute deviation, the share of samples more than 100 raw units from the median, and the variance of the first difference. The effect of contact on the model inputs was estimated by computing band powers (delta 1 to 4, theta 4 to 8, alpha 8 to 13, beta 13 to 30 and gamma 30 to 45 Hz) from the raw waveform of each 10 s window with Welch periodograms of 2 s segments, and comparing the log power at intermediate or poor contact with that at good contact within the same participant, session and electrode (and task on UNIVERSE), for cells with three or more windows at each level.

## 4.7. Substitution Benchmark on UNIVERSE

A substitution benchmark on UNIVERSE, specified before the band powers of the everyday-life recordings were extracted, tested contact-aware training where the EEG carries the signal. The windows were the 10 s laboratory task windows of four tasks, with 20 features (five log band powers at four electrodes), each standardized within its recording by the median and scaled median absolute deviation of the windows below poor contact at that electrode. Donor windows were the 10 s windows of all recordings, laboratory and everyday life, in which an electrode was at poor contact (mean indicator 3.5 or more). In 11 folds of two held-out participants, with three validation participants and donors from the training participants only, each test window was scored clean and with one or two randomly chosen electrodes replaced by donors of the same electrode, five draws each. The primary endpoint was the macro one-versus-rest ROC-AUC averaged over these ten conditions, with participant-cluster bootstrap intervals. Stop rules required at least 200 donor windows per electrode from eight or more participants, a logistic-regression ROC-AUC of 0.65 or more with an interval above 0.60, and a loss from substitution for the standard network with an interval above zero. Six PyTorch models, each averaged over two seeds, separated the components: a multilayer perceptron on the 20 features (standard network), an encoder shared across electrodes with attention pooling, and the same pooling with the contact level of each electrode as an input to its pooling score (contact-aware gate), each with and without substitution training, in which one electrode of a training window was replaced by a donor with probability 0.5. A further comparison, specified before it was run, changed only the replacement: real poor-contact windows, electrode dropout (features at the recording median), Gaussian noise (SD 3) or windows drawn at random from the training participants. The three contrasts of the contact-aware gate form one Holm-adjusted family, and five further seeds checked seed dependence. The hypotheses were that, with substitution training, the gate exceeds attention pooling (U-H1) and the standard network (U-H2), and that substitution training alone improves the standard network (U-H3). The benchmark was run with normalization over the whole recording and repeated with online normalization from the first 30 windows below poor contact.

## 4.8. Full-Stream Evaluation and Calibration

Every 10-round window of the 77 sessions of all 20 participants was scored, the held-out participant by its fold model and the five participants outside the matched design by the mean of the fold models. A window enters the evaluation at lead L (L = 1, 2, 3) only if round t + L exists in its session, which leaves 6,202, 6,125 and 6,048 windows. Probabilities were calibrated by Platt scaling fitted on the validation participants of each fold only, and the alert threshold was the best-F1 threshold on the validation participants' recordings. Alerts count as false on lead-one windows whose outcome is observed and negative; an alert precedes a report when it falls in any of the three rounds before it.

## 4.9. Temporal Sensitivity Test

The temporal sensitivity test (H3) masks, in each held-out window, the k rounds with the highest final-position attention (Equation 9) by setting them to the running session mean, and compares the absolute change in predicted probability with the mean change over 30 random k-round masks. Window differences are averaged within participant and over the ten seeds, and tested with a one-sided Wilcoxon signed-rank test, for k = 1, 2 and 3, with the final round excluded (confirmatory) and with all rounds eligible. As a reference, each round was also occluded alone, the k rounds with the largest single-round change were masked together, and the occlusion and attention rankings were compared within each window (Spearman correlation).

## 4.10. Implementation

The pipeline was implemented in Python. The neural models used a NumPy implementation of the architecture with reverse-mode differentiation whose gradients were verified against finite differences (maximum absolute error below 10^−7^); random forests and logistic regressions used scikit-learn. CAFT has 71,310 parameters; training one fold takes about three seconds and scoring one window 0.3 ms on a CPU. A PyTorch implementation, which reproduced the logits of the reference implementation to within 10^−7^ from the same weights, is included in the code release.

# 5. Results

## 5.1. Contact Indicator as a Measure of Signal Quality (RQ1)

The contact score tracked raw-signal quality, so **H1 is supported**. Within sessions, a poorer contact score went with a larger standard deviation of the raw EEG in 54 of 55 CogBeacon sessions (median ρ = 0.33; Wilcoxon p \< 0.001), and the median standard deviation was 149.2 in the 383 rounds with a mean score of 2 or worse against 23.8 in the 3,574 rounds with optimal contact, a ratio of 6.3.

Table 4 and Figure 3 characterize the indicator per electrode. On CogBeacon the association held at every electrode, in 25 of 28, 20 of 20, 27 of 27 and 31 of 33 sessions with varying contact (median ρ from 0.32 to 0.40; each p \< 0.001). Over the four electrodes, the median standard deviation of the raw signal was 21.6 at good contact, 54.5 at intermediate contact and 203.1 at poor contact, ratios of 2.5 (2.1 to 3.4) and 9.4 (8.0 to 11.1) to good contact. Contact was specific to the electrode and persistent: the two ear electrodes agreed (κ = 0.72) while the other pairs did not (κ from 0.08 to 0.20), electrode 3 (AF8) reported poor contact in 46% of rounds against 1 to 3% for the others, and an electrode changed level between consecutive rounds in 5% of cases.

On FatigueSet the fit indicator rose with the standard deviation of the raw waveform in 29 of 35 sessions (median ρ = 0.36; Wilcoxon p \< 0.001) and at each electrode; the median standard deviation was 22.6, 80.1 and 549.9 at good, intermediate and poor fit, ratios of 3.5 (2.8 to 4.5) and 24.3 (19.4 to 28.2). The band-power stream of this device is not a substitute for the raw signal when an indicator is validated: its variability fell as the fit worsened, because the stream stopped updating in 53% of poor-fit windows (Supplementary Section S2). On UNIVERSE the indicator rose with the raw standard deviation in 128 of 128 recordings with varying contact (median ρ = 0.48; Wilcoxon p \< 0.001), in 46 of 46 laboratory sessions and 82 of 82 everyday-life recordings. Over 189 h of recording the median standard deviation was 14.7, 38.5 and 713.4 at good, intermediate and poor contact, ratios of 2.6 (2.4 to 2.9) and 48.4 (37.7 to 55.2). One electrode or more was below good contact in 50% of the 10 s windows, so reduced contact is a common condition of use. With participants as the unit, the association was positive in 14 of 15 participants on CogBeacon (sign test p = 0.001), 10 of 12 on FatigueSet (p = 0.039) and 24 of 24 on UNIVERSE (p \< 0.001).

The three raw-waveform references agreed with the indicator. On CogBeacon the median absolute deviation, the share of outlying samples and the variance of the first difference each rose with the contact score in 34 of the 35 sessions with at least five rounds at good and five at reduced contact on an electrode (sign test p \< 0.001), and at poor contact a median of 62% of the samples were outliers, against none at good contact. On UNIVERSE they rose in 121, 128 and 127 of 128 recordings, and the share of samples clipped at the converter limits rose in all 125 recordings in which clipping occurred.

**Table 4.** Raw EEG variability by contact level and electrode in three corpora (median SD in the raw units of each device; recordings are those with varying contact).

| **Corpus** | **Electrode** | **Poor contact (%)** | **Good** | **Intermediate** | **Poor** | **Poor to good ratio (95% CI)** | **Positive recordings** | **Median ρ** |
|---------|--------|--------|------|---------|------|-------------|----------|--------|
| CogBeacon  | 1 (TP9)       | 2                    | 28.1     | 55.3             | 131.7    | 4.7 (0.7 to 7.5)                | 25 of 28                | 0.32         |
| CogBeacon  | 2 (AF7)       | 3                    | 13.3     | 51.5             | 202.1    | 15.2 (2.3 to 18.5)              | 20 of 20                | 0.32         |
| CogBeacon  | 3 (AF8)       | 46                   | 12.5     | 75.1             | 204.6    | 16.3 (13.0 to 20.3)             | 27 of 27                | 0.40         |
| CogBeacon  | 4 (TP10)      | 1                    | 29.7     | 52.2             | 133.8    | 4.5 (0.7 to 7.9)                | 31 of 33                | 0.33         |
| FatigueSet | TP9           | 17                   | 56.2     | 79.0             | 572.1    | 10.2 (4.6 to 17.2)              | 27 of 35                | 0.39         |
| FatigueSet | AF7           | 2                    | 18.1     | 121.6            | 471.2    | 26.1 (1.0 to 41.4)              | 19 of 21                | 0.34         |
| FatigueSet | AF8           | 2                    | 19.5     | 75.3             | 447.7    | 23.0 (1.3 to 35.3)              | 22 of 23                | 0.32         |
| FatigueSet | TP10          | 13                   | 49.8     | 77.4             | 536.5    | 10.8 (5.1 to 15.4)              | 26 of 35                | 0.39         |
| UNIVERSE   | TP9           | 5                    | 23.9     | 37.9             | 661.2    | 27.7 (22.1 to 35.1)             | 123 of 124              | 0.61         |
| UNIVERSE   | AF7           | 3                    | 12.0     | 48.4             | 760.6    | 63.3 (55.9 to 72.0)             | 126 of 126              | 0.35         |
| UNIVERSE   | AF8           | 3                    | 11.0     | 125.2            | 705.3    | 63.8 (52.9 to 76.9)             | 122 of 122              | 0.34         |
| UNIVERSE   | TP10          | 6                    | 22.6     | 38.3             | 578.3    | 25.6 (22.4 to 35.8)             | 122 of 123              | 0.64         |

![](media/media/rId57.png){width="6.26in"}

**Figure 3.** Median SD of the raw EEG at each contact level, by electrode and corpus.

## 5.2. Effect of Reduced Contact on Band-Power Features

Reduced contact changed the features that fatigue models use, already at the intermediate level (Table 5). At intermediate contact the band power computed from the raw waveform was higher in every band on both corpora, by a factor of 1.2 to 2.3 on UNIVERSE (595 comparisons in 22 participants) and 1.4 to 5.4 on FatigueSet (105 comparisons in 12 participants), and every interval excluded zero. The increase was largest in the delta and theta bands. Relative to the spread of the good-contact windows, the shift was 0.7 to 1.1 standard deviations on UNIVERSE and 0.2 to 1.8 on FatigueSet, and at poor contact on FatigueSet it reached 2.4 to 4.2 standard deviations (40 comparisons). Since one electrode or more was below good contact in half of the UNIVERSE windows, a model trained on clean recordings receives inputs displaced by this amount in ordinary use.

**Table 5.** Change in band power at reduced contact relative to good contact: power ratio and shift in SD units (median, 95% CI).

| **Band** | **UNIVERSE, intermediate: ratio** | **UNIVERSE, intermediate: SD** | **FatigueSet, intermediate: ratio** | **FatigueSet, intermediate: SD** | **FatigueSet, poor: ratio** | **FatigueSet, poor: SD** |
|--------|-----------|-----------|-----------|-----------|-----------|-----------|
| Delta    | 2.3 (1.9 to 2.6)                  | 1.09 (1.02 to 1.18)            | 5.4 (3.3 to 8.5)                    | 1.77 (1.32 to 1.94)              | 39.1 (12.5 to 128.4)        | 4.06 (3.42 to 4.83)      |
| Theta    | 1.9 (1.7 to 2.1)                  | 1.07 (0.97 to 1.16)            | 2.9 (2.3 to 4.2)                    | 1.41 (0.85 to 1.81)              | 39.1 (27.4 to 79.3)         | 4.24 (2.58 to 8.84)      |
| Alpha    | 1.5 (1.4 to 1.7)                  | 1.08 (0.93 to 1.20)            | 1.9 (1.5 to 3.2)                    | 0.69 (0.30 to 0.99)              | 13.1 (7.2 to 51.2)          | 2.69 (1.38 to 7.25)      |
| Beta     | 1.2 (1.2 to 1.3)                  | 0.88 (0.74 to 0.99)            | 1.5 (1.3 to 2.5)                    | 0.43 (0.15 to 0.76)              | 10.9 (5.3 to 50.6)          | 2.45 (0.76 to 4.76)      |
| Gamma    | 1.2 (1.1 to 1.3)                  | 0.68 (0.53 to 0.85)            | 1.4 (1.1 to 2.2)                    | 0.25 (0.02 to 0.76)              | 7.7 (3.1 to 47.6)           | 2.48 (0.52 to 4.67)      |

## 5.3. Discrimination on Clean Recordings

On clean recordings CAFT reached a pooled ROC-AUC of 0.731 (95% CI 0.662 to 0.802) as a ten-seed ensemble. Table 6 compares this value with the results published for the same corpus and matched design \[46\]: CAFT is above all seven published models, including the Transformer (0.610) and the task-and-timing random forest (0.707), by +0.024 over the latter. Over twenty seeds CAFT reached 0.722, also above the best published value (0.707). Refitted here on the same windows and folds, the task-feature random forest reached 0.726, a paired difference from CAFT of +0.005 (−0.056 to 0.067), and the all-feature forest 0.724 (+0.007; 95% CI −0.041 to 0.068). With the corrected facial indicator the facial channel no longer carries round duration: the logistic regression on facial features reached 0.616, and the face-detection share alone 0.410, against 0.676 for the raw frame count. EEG alone is at chance on this corpus and task performance is the most informative channel, which bounds what fusion can add on clean recordings.

**Table 6.** CAFT and the results published for CogBeacon under the same matched lead-one design.

| **Model**           | **Source**       | **Inputs**               | **ROC-AUC (95% CI)**       | **CAFT minus published** |
|------------------|------------|---------------|---------------|------------|
| Random forest | Published \[46\] | EEG | 0.505 (0.456 to 0.557) | +0.226 |
| Logistic regression | Published \[46\] | All | 0.602 (0.541 to 0.669) | +0.129 |
| Transformer | Published \[46\] | All | 0.610 (0.541 to 0.692) | +0.121 |
| Random forest | Published \[46\] | EEG + facial | 0.611 (0.551 to 0.672) | +0.120 |
| Random forest | Published \[46\] | Facial | 0.622 (0.537 to 0.694) | +0.109 |
| Random forest | Published \[46\] | All | 0.659 (0.612 to 0.733) | +0.072 |
| Random forest | Published \[46\] | Task and timing | 0.707 (0.645 to 0.789) | +0.024 |
| **CAFT (proposed)** | This study       | All + quality indicators | **0.731** (0.662 to 0.802) | ---                      |

## 5.4. Robustness to Channel Degradation (RQ2)

Table 7 and Figure 4 report the fixed test bank. With real poor-quality rounds substituted into the held-out windows, CAFT kept a mean ROC-AUC of 0.717, against 0.696 for the same model with standard training. All three H2 contrasts were tested together. CAFT exceeded standard training by +0.020 (95% CI 0.008 to 0.035; Holm-adjusted p < 0.001) and concatenation fusion with the same degradation training by +0.026 (0.010 to 0.049; p = 0.001); both are supported. Its difference from CAFT without quality inputs was −0.001 (−0.018 to 0.014; p = 0.587), not supported: the quality inputs did not add to the robustness. **H2 is supported for degradation training and for the gate, and not for the indicators as model inputs.** In practical terms, at a specificity of 80% under real degradation CAFT detected 49% of the pre-report windows against 45% with standard training, a difference of 4 percentage points (95% CI 1 to 8). The gain held with synthetic replacements (+0.025; 95% CI 0.016 to 0.038) and on clean recordings (+0.022; 95% CI 0.006 to 0.039), so the robustness did not cost discrimination on clean recordings.

Models that depend on one sensor channel lost their discrimination when it degraded. With the facial channel replaced, the facial logistic regression fell from 0.616 to 0.555 and the facial random forest from 0.636 to 0.554, while CAFT held 0.702. Over both degraded channels CAFT exceeded the forest on EEG plus facial features by +0.159 (0.108 to 0.227). The forests that include task features were little affected by degradation of the sensor channels, and their differences from CAFT had intervals that include zero: −0.010 (−0.063 to 0.051) for the task-feature forest and +0.002 (−0.052 to 0.066) for the all-feature forest. Degrading the EEG channel lowered no model, since EEG carries no fatigue signal in this corpus: CAFT scored 0.731 with the EEG channel replaced and standard training 0.714. The difference between the two models was therefore carried by the facial channel, where CAFT held 0.702 against 0.678, and Figure 4b shows that the separation widened as more facial rounds were replaced. The all-feature forest with degradation training (0.719 under real degradation) shows that the training scheme also helps a non-neural model when it is given the degraded copies.

**Table 7.** Pooled ROC-AUC on the fixed test bank (corrected facial indicator; real degraded: mean over four levels, two modalities and ten draws per condition; identical draws for all models).

| **Model** | **Clean** | **Degraded, real** | **EEG degraded** | **Facial degraded** | **Degraded, synthetic** | **CAFT minus model, degraded real (95% CI)** | **Holm p** |
|------------------|------|---------|---------|---------|---------|----------------|------|
| **CAFT (proposed)** | 0.731 | 0.717 | 0.731 | 0.702 | 0.707 | --- | --- |
| CAFT without quality inputs | 0.731 | 0.718 | 0.728 | 0.708 | 0.707 | −0.001 (−0.018 to 0.014) | 0.587 |
| Concatenation fusion, degradation training | 0.704 | 0.691 | 0.707 | 0.675 | 0.677 | +0.026 (0.010 to 0.049) | 0.001 |
| Gated fusion, standard training | 0.709 | 0.696 | 0.714 | 0.678 | 0.682 | +0.020 (0.008 to 0.035) | <0.001 |
| Concatenation fusion, standard training | 0.687 | 0.675 | 0.696 | 0.655 | 0.659 | +0.041 (0.020 to 0.072) | --- |
| RF, task | 0.726 | 0.726 | 0.726 | 0.726 | 0.726 | −0.010 (−0.063 to 0.051) | --- |
| RF, all, degradation training | 0.716 | 0.719 | 0.729 | 0.708 | 0.713 | −0.002 (−0.053 to 0.058) | --- |
| RF, all | 0.724 | 0.715 | 0.720 | 0.710 | 0.707 | +0.002 (−0.052 to 0.066) | --- |
| LR, all | 0.580 | 0.589 | 0.607 | 0.571 | 0.555 | +0.127 (0.077 to 0.184) | --- |
| RF, facial | 0.636 | 0.595 | 0.636 | 0.554 | 0.585 | +0.122 (0.048 to 0.211) | --- |
| LR, facial | 0.616 | 0.586 | 0.616 | 0.555 | 0.571 | +0.131 (0.068 to 0.198) | --- |
| RF, EEG + facial | 0.586 | 0.558 | 0.568 | 0.547 | 0.538 | +0.159 (0.108 to 0.227) | --- |

![](fig/Fig4.png){width="6.2in"}

**Figure 4.** Pooled ROC-AUC as the share of rounds replaced by real poor-quality rounds increases, on the fixed test bank. Bands are participant-cluster bootstrap 95% intervals for CAFT and for standard training.

## 5.5. Source of the Robustness

Table 8 separates the components. Degradation training supplied the robustness, and the form of the replacement mattered less than exposure to a degraded channel. Modality dropout and real replacement rounds alone reached the same ROC-AUC under real degradation as the proposed scheme (differences +0.001 and −0.003, intervals including zero), while Gaussian-noise replacement alone stayed below it (+0.016; 95% CI 0.003 to 0.030). Choosing the real replacements by poor contact did not add measurably: the pre-specified donor family gave +0.004 (−0.007 to 0.017) over replacements drawn at random and +0.006 (−0.007 to 0.017) over best-contact replacements, Holm-adjusted p = 0.350 for both, so neither contrast is supported. Donors chosen on the raw contact level, as in the test bank, gave the same result (Supplementary Section S5). The gate contributed independently of training: with degradation training, gated fusion exceeded concatenation fusion on clean (+0.028; 95% CI 0.009 to 0.049) and degraded recordings.

The gain over standard training did not depend on the facial indicator, the seeds or the controls. On a second set of ten seeds it was +0.028 (0.014 to 0.042), and over all twenty seeds +0.025 (0.013 to 0.038), with CAFT at 0.722 on clean recordings and 0.711 under real degradation. In the frame-count configuration it was +0.028 (0.007 to 0.054) on the same bank. Removing the 77 matched controls that shared rounds with their case window, which left 195 windows, gave a gain of +0.025; 95% CI 0.007 to 0.047 (Table 8). The gain also held under joint and contiguous degradation, absent channels, heavy-tailed noise and an independent donor pool (+0.013 to +0.025, all intervals above zero; Supplementary Table S11), and with the task channel corrupted CAFT exceeded the task-feature forest by +0.083 (95% CI 0.027 to 0.138). In that condition standard training scored 0.642 and CAFT 0.648 (+0.006; 95% CI −0.005 to 0.023); degradation training covers the two sensor channels, not the task channel. Scored with shuffled, missing, stale or falsely raised indicators, the trained model changed by at most 0.014 in ROC-AUC (Supplementary Section S3).

**Table 8.** Contrasts that separate degradation training, the replacement pool, the quality indicators and the gate (ROC-AUC under real degradation on the fixed test bank).

| **Contrast** | **Configuration** | **Model ROC-AUC** | **CAFT minus model (95% CI)** | **Holm p** |
|------------------|-------------|-------|----------------|------|
| Training: modality dropout | Corrected | 0.716 | +0.001 (−0.009 to 0.011) | --- |
| Training: real rounds only | Corrected | 0.720 | −0.003 (−0.013 to 0.007) | --- |
| Training: Gaussian noise only | Corrected | 0.701 | +0.016 (0.003 to 0.030) | --- |
| Training: standard (H2) | Corrected | 0.696 | +0.020 (0.008 to 0.035) | <0.001 |
| Replacement pool: random rounds | Corrected | 0.712 | +0.004 (−0.007 to 0.017) | 0.350 |
| Replacement pool: best-contact rounds | Corrected | 0.711 | +0.006 (−0.007 to 0.017) | 0.350 |
| Quality inputs removed (H2) | Corrected | 0.718 | −0.001 (−0.018 to 0.014) | 0.587 |
| Concatenation fusion, degradation training (H2) | Corrected | 0.691 | +0.026 (0.010 to 0.049) | 0.001 |
| Concatenation fusion, standard training | Corrected | 0.675 | +0.041 (0.020 to 0.072) | --- |
| Training: standard | Frame-count indicator | 0.677 | +0.028 (0.007 to 0.054) | --- |
| Training: standard, overlapping controls removed | Corrected, 195 windows | 0.725 | +0.025 (0.007 to 0.047) | --- |

## 5.6. Contact-Aware Training Where the EEG Carries the Signal

On UNIVERSE, where the EEG identifies the task, training with real poor-contact windows made the models robust (Table 9). All stop rules were met: there were 8,230 poor-contact donor windows (1,802 to 2,502 per electrode, from all 24 participants, 59% from everyday-life recordings), a logistic regression reached 0.775 (0.738 to 0.809) on clean windows, and real poor-contact windows lowered the standard network from 0.799 to 0.542 across 18,945 task windows of 22 held-out participants. With substitution training the contact-aware gate had the highest ROC-AUC, 0.814 on clean windows and 0.791 (0.755 to 0.824) with electrodes replaced, exceeding the standard network (U-H2) by +0.249 (0.216 to 0.277) and attention pooling with the same training (U-H1) by +0.005 (0.002 to 0.008); substitution training alone raised the standard network by +0.170 (0.142 to 0.195; U-H3). A replaced electrode received a mean gate weight of 0.011, against 0.25 for an equal share, lower than in the clean window in 22 of 22 participants. With online normalization the standard network fell from 0.718 to 0.550, substitution training raised it by +0.087 (0.069 to 0.104), and the gate held 0.719 (0.688 to 0.750), +0.170 (0.145 to 0.193) above the standard network; attention pooling with the same training also held 0.719, so U-H1 was not supported in that setting. With whole-recording normalization, attention pooling alone raised ROC-AUC from 0.542 to 0.765 and substitution training alone to 0.712; with the contact input, the two together reached 0.791. The form of the replacement mattered on this corpus (Supplementary Table S10). In the contact-aware gate, real poor-contact windows exceeded electrode dropout by +0.010 (0.006 to 0.013), random windows by +0.012 (0.008 to 0.015) and Gaussian noise by +0.004 (0.000 to 0.007), with Holm-adjusted p < 0.001, < 0.001 and = 0.020. In the standard network the differences were +0.166 (0.138 to 0.191), +0.113 (0.092 to 0.131) and +0.159 (0.134 to 0.182). The gains over dropout and random windows held with online normalization and in a second set of five seeds; the small gain of the gate over Gaussian noise did not (−0.004 and +0.001, intervals including zero).

**Table 9.** Task identification on UNIVERSE with real poor-contact windows substituted: macro ROC-AUC (normalization over the whole recording).

| **Model**                         | **Contact input** | **Substitution training** | **Clean** | **One electrode replaced** | **Two electrodes replaced** | **Replaced, mean (95% CI)** |
|----------------|--------|----------|-------|---------|---------|----------------|
| Standard network                  | No                | No                        | 0.799     | 0.557                      | 0.528                       | 0.542 (0.536 to 0.549)      |
| Standard network                  | No                | Yes                       | 0.808     | 0.770                      | 0.655                       | 0.712 (0.680 to 0.742)      |
| Attention pooling over electrodes | No                | No                        | 0.805     | 0.783                      | 0.747                       | 0.765 (0.730 to 0.800)      |
| Attention pooling over electrodes | No                | Yes                       | 0.811     | 0.800                      | 0.772                       | 0.786 (0.749 to 0.820)      |
| Contact-aware gate                | Yes               | No                        | 0.808     | 0.783                      | 0.744                       | 0.763 (0.731 to 0.794)      |
| **Contact-aware gate (proposed)** | Yes               | Yes                       | 0.814     | 0.803                      | 0.778                       | 0.791 (0.755 to 0.824)      |

## 5.7. Full-Stream Prediction and Calibration

On the full recording stream, 77 of 6,202 windows (1.2%) preceded a report by one round (Table 10). With its uncalibrated scores, CAFT ranked these windows with a ROC-AUC of 0.725 and a PR-AUC of 0.046, 3.7 times the base rate; the differences from the task-feature forest were +0.026 (−0.029 to 0.065) and +0.007 (−0.009 to 0.028). With the calibrated probabilities, which are fitted separately in each fold and drive the alerts, the pooled ROC-AUC and PR-AUC were 0.702 and 0.040, against 0.678 and 0.035 for the forest. Discrimination fell with the horizon, to 0.662 two rounds and 0.579 three rounds before the report. The class-weighted loss placed the matched-window probabilities above the 25% case rate (Figure 5a): the Brier score was 0.200 against 0.188 for a constant prediction, with an expected calibration error of 0.19. Platt scaling fitted on the validation participants lowered the Brier score to 0.163 (skill +0.130) and the calibration error to 0.015, and on the stream the calibrated probabilities matched the observed report rate across deciles (Figure 5b; calibration error 0.004; Brier skill +0.008). At the threshold chosen on the validation participants, CAFT raised 1.5 alerts per 100 rounds, 1.3 of them false, at a window specificity of 0.986, and alerted within the three rounds before 13% of the reports. The task-feature forest, with its own validation threshold, raised 3.7 alerts per 100 rounds and alerted before 21% of the reports. At the same alert rate, standard training alerted before 18% of reports, against 13% for CAFT. These operating points show what the present models can offer as monitors: a ranking well above chance, calibrated probabilities, and alerts that precede a minority of reports.

**Table 10.** Full-stream prediction of fatigue reports and calibration (all 20 participants; calibration fitted on validation participants only; alerts use the calibrated probabilities).

| **Measure** | **CAFT** | **Standard training** | **RF, task** |
|------------------|--------|--------|--------|
| ROC-AUC, one round ahead, uncalibrated score | 0.725 | 0.703 | 0.698 |
| ROC-AUC, one round ahead, calibrated probability | 0.702 | 0.680 | 0.678 |
| PR-AUC, one round ahead, uncalibrated score | 0.046 | 0.042 | 0.039 |
| PR-AUC, one round ahead, calibrated probability | 0.040 | 0.055 | 0.035 |
| ROC-AUC, two rounds ahead, uncalibrated score | 0.662 | 0.636 | 0.657 |
| ROC-AUC, three rounds ahead, uncalibrated score | 0.579 | 0.558 | 0.601 |
| Brier skill, stream, calibrated | +0.008 | +0.007 | +0.002 |
| Brier score, matched windows, uncalibrated | 0.200 | 0.207 | 0.177 |
| Brier score, matched windows, calibrated | 0.163 | 0.167 | 0.163 |
| Calibration error, matched windows, calibrated | 0.015 | 0.030 | 0.026 |
| Calibration error, stream, calibrated | 0.004 | 0.004 | 0.005 |
| Alerts per 100 rounds (calibrated probability) | 1.5 | 1.5 | 3.7 |
| False alerts per 100 rounds | 1.3 | 1.4 | 3.5 |
| Window sensitivity / specificity | 0.10 / 0.986 | 0.10 / 0.986 | 0.16 / 0.964 |
| Reports preceded by an alert (%) | 13 | 18 | 21 |

![](fig/Fig5.png){width="6.2in"}

**Figure 5.** Reliability of CAFT probabilities: (a) matched windows, class-weighted output and after Platt scaling (equal-width bins); (b) full stream one round before a report, calibrated probabilities (deciles; Wilson 95% intervals).

## 5.8. Temporal Sensitivity Test (RQ3)

Table 11 reports the temporal sensitivity test of CAFT over ten seeds. With the final round excluded, masking the rounds with the highest attention changed the predictions more than random masking in 15, 15 and 14 of 15 participants for one, two and three masked rounds (Holm-adjusted p \< 0.001 each), so **H3 is supported**. With all rounds eligible the counts were 14, 11 and 8 of 15. Single seeds were far less consistent: for one masked round with all rounds eligible, the number of participants with a larger attention-guided change ranged from 1 to 13 across the ten seeds. Occlusion gave a reference for the size of these effects: with all rounds eligible, masking the rounds whose individual occlusion changed the prediction most changed it by 0.213 to 0.217, two to five times the attention-guided change, and the attention and occlusion rankings agreed weakly (median Spearman ρ = 0.11).

**Table 11.** Temporal sensitivity test of CAFT over ten seeds: absolute change in predicted probability after masking the most-attended, random or most-occluding rounds.

| **Rounds masked** | **Eligible rounds** | **Change, attention** | **Change, random** | **Change, occlusion** | **Participants larger (of 15)** | **Wilcoxon p** |
|--------|-----------|---------|---------|---------|-----------|-----------|
| 1 | Final excluded | 0.022 | 0.016 | 0.035 | 15 | <0.001 |
| 1 | All | 0.047 | 0.034 | 0.213 | 14 | <0.001 |
| 2 | Final excluded | 0.035 | 0.027 | 0.051 | 15 | <0.001 |
| 2 | All | 0.073 | 0.063 | 0.217 | 11 | 0.006 |
| 3 | Final excluded | 0.045 | 0.038 | 0.064 | 14 | <0.001 |
| 3 | All | 0.097 | 0.090 | 0.217 | 8 | 0.068 |

## 5.9. Further Analyses

Several analyses were run in the frame-count configuration and are reported in full in the Supplementary Material; none changes the conclusions above. Averaged over participants, the ROC-AUC of CAFT was 0.782 on clean recordings and 0.770 under real degradation, against 0.724 and 0.724 with standard training and 0.776 for the task-feature forest, and under degradation CAFT was at least as high as standard training in 12 of 15 participants (Wilcoxon p = 0.017). With each participant left out in turn, the degradation-training gain ranged from +0.021 to +0.030 and the advantage of the gate over concatenation fusion from +0.020 to +0.035, positive in all 15 cases, so neither result rests on one participant. Trained with a single seed, degradation training gave a higher ROC-AUC under real degradation than standard training in 8 of 10 seeds.

Training on every valid window of the training participants, about 4,300 windows per fold in place of about 190, lowered the ROC-AUC on the matched test windows for every model: 0.667 for CAFT, 0.649 for gated fusion with standard training, 0.664 for the task-feature forest and 0.613 for the all-feature forest. Windows drawn from whole sessions differ mainly between sessions and between early and late rounds, which does not separate a pre-report window from its matched controls, so training on matched windows was retained. With windows of 5, 7 and 15 rounds CAFT reached 0.723, 0.730 and 0.695, against 0.716 with 10 rounds in that configuration. An electrode-level variant of the EEG branch, with one token per electrode and a contact-conditioned reliability weight, reached 0.707 on clean recordings and 0.704 under real replacement, against 0.716 and 0.709 for CAFT, so the modality-level gate was retained. Under heavy-tailed noise, which no model had seen in training, CAFT exceeded GRU, LSTM and temporal convolutional networks by 0.056 to 0.110, with every interval above zero; on clean recordings and under real replacement their differences from CAFT had intervals that include zero.

# 6. Discussion

The study set out to make a multimodal fatigue model usable on consumer sensors, where a channel can degrade at any time, and to establish what the devices' own quality indicators measure. The first finding concerns the measurement. The headset contact indicator tracked the spread of the raw EEG in almost every session, at every electrode and on three corpora, in the laboratory and in everyday use, and three references computed from the raw waveform agreed with it. Reduced contact is not a rare event: one electrode or more was below good contact in half of the UNIVERSE windows, and at the intermediate level band powers were already displaced by 0.7 to 1.1 standard deviations of their good-contact values. A device indicator validated in this way can be used to label real degraded recordings, which is the role it plays in CAFT. The FatigueSet band-power stream, whose variability fell rather than rose at poor fit because it stopped updating, shows that such a validation has to use the raw signal.

The second finding concerns robustness. Training with degraded channels preserved discrimination when a channel was replaced by real poor-quality rounds. The gain over standard training was supported on the fixed test bank with Holm adjustment, held with synthetic replacements and on clean recordings, held in the frame-count configuration, on a second seed set and in five further degradation families, and held on a second corpus where the EEG carries the signal. In practical terms it raised the share of pre-report windows detected at 80% specificity by about four percentage points. The benchmark also showed how misleading performance on clean recordings can be: models built on the facial channel lost most of their discrimination when that channel degraded, so a monitor selected on clean held-out discrimination alone can be among the least reliable in use. The task-based forests held up because sensor contact cannot degrade the task channel, and when the task channel itself was corrupted CAFT held 0.648 against 0.565 for the task-feature forest, because fusion leaves it two other channels to draw on.

The third finding concerns the mechanism, and it defines the role of the indicators. Exposure to a degraded channel during training supplied the robustness: modality dropout and real replacement rounds alone reached the same ROC-AUC as the proposed combination, Gaussian noise alone fell short of it, and choosing the real rounds by poor contact rather than at random did not add measurably on CogBeacon. The gate added to the robustness independently of training, exceeding concatenation fusion trained the same way in a confirmatory test. As model inputs the indicators added no measurable robustness, and the trained model changed by at most 0.014 in ROC-AUC when they were shuffled, missing or wrong at test time, so it tolerated erroneous indicators under the evaluated degradation conditions (frame-count configuration); degraded rounds differ enough from clean ones in their features that the encoder recognizes them without being told. The same pattern appeared on UNIVERSE, where substitution training raised a standard network from 0.542 to 0.712 under real poor contact, attention pooling over electrodes alone raised it to 0.765, and the contact input added +0.005 at most. There the form of the replacement mattered: real poor-contact windows exceeded electrode dropout and random windows in both the standard network and the gate, so recordings that the device flags are the better training material when the degraded channel carries the signal. Published ablations point the same way: removing the quality-aware gate changed quadrant accuracy by 0.1 points in SGMT \[29\], and removing the uncertainty weighting changed RMSE from 0.151 to 0.155 in TMU-Net \[25\]. For consumer fatigue monitoring the practical consequence is that the device indicator is most useful before deployment, to validate the measurement and to supply real degraded recordings for training, and that a deployed model need not depend on the indicator being correct.

These findings bear on how robustness claims for multimodal monitors are made. The quality-aware models of Section 2.2 estimate quality from the signal and probe their gates with synthetic occlusion, masking or noise \[29,30\]; under such probes a gate that reacts to the probe can appear to be the source of robustness. Replacing a channel by real recordings that the device itself flagged, scoring every model on the same bank of replacements and testing the gate, the indicators and the training in one confirmatory family separates these sources, and here it located the robustness in training and in the learned weighting of channels. CogMoE reports 4.7 points of accuracy for quality-based over modality-based routing, under cross-validation in which segments of a participant appear in training and test folds \[30\]; under participant-level validation the corresponding effect in CAFT and in the two published ablations was close to zero. A practical protocol follows for consumer sensing: validate the device indicator against the raw waveform per electrode; use it to assemble a pool of real degraded recordings; train with exposure to degraded channels; and report discrimination on a fixed bank of such recordings next to discrimination on clean recordings, with the comparison against models that rely on a single channel.

The full-stream evaluation places the matched-design results in the setting of continuous monitoring. CAFT ranked the windows one round before a report well above chance and its calibrated probabilities matched the observed report rate, but discrimination fell two and three rounds ahead and alerts preceded a minority of reports. The model therefore predicts upcoming self-reported fatigue events over a short horizon, and the monitoring results establish a proof of concept with calibrated probabilities on the full recording stream.

The comparison of training sets has a methodological consequence. Using every round of the training sessions gave more than twenty times as many windows and lower ROC-AUC on the matched test windows for neural and reference models alike. Models trained on whole sessions learn differences between sessions and between positions in a session; the matched design removes these by construction, and only training on matched windows targets the comparison that the evaluation makes.

The temporal sensitivity test bears on interpretability. Averaged over ten seeds and with the final round excluded, the attended rounds influenced the prediction more than random rounds in nearly every participant, but single seeds disagreed and direct occlusion found rounds with effects 1.4 to 1.6 times as large. A display that shows a user or clinician which earlier rounds drove a warning should therefore be based on occlusion of the rounds.

The comparison with the task-feature forest needs care. On clean recordings CAFT had the higher point estimate and under real sensor degradation the forest had, with intervals that include zero in both cases. The forest relies on the one channel that sensor contact cannot degrade, so the comparison under sensor degradation favours it by construction; when the task channel itself was corrupted, the forest lost most of its discrimination and CAFT kept most of its own. The two models fail in different conditions, and a deployed monitor would gain from the fusion of all three channels precisely when the task log is unreliable, for example when a person pauses, switches tasks or is interrupted.

The study has limitations. The matched benchmark has 68 cases from 15 participants, so intervals are wide and differences of a few hundredths in ROC-AUC between strong models cannot be resolved; CAFT and the task-feature forest could not be separated on clean or degraded data. The outcome is a button press that reports fatigue. The fatigue results come from one corpus and one task; the contact indicator was examined on three corpora, and contact-aware training was tested on a second corpus for task identification. Degradation was imposed on recorded windows by substituting real poor-quality rounds, which reproduces the features of such rounds and leaves out any concurrent change in the other channels. The quality indicators exist for two of the three channels, and cutoff-based metrics depend on validation sets of three participants. The contact indicator is coarse: it takes a few discrete levels per electrode, CogBeacon summarizes it per task round, and on one electrode of that headset it reported poor contact in almost half of the rounds, so the indicator characterizes the recording at the resolution of a round rather than of a sample. The facial channel was recorded at two frames per second, which limits what facial movement can contribute. All three corpora were recorded with headsets of one product family (Muse), so the indicator results apply to that family. Except for Sections S5 and S6, the secondary analyses in the Supplementary Material were run in the frame-count configuration.

Two directions follow. The benchmark and the training scheme apply to any multimodal recording in which a device reports quality, and corpora with more participants and with physiological channels that carry more of the fatigue signal would show how much robustness training adds when the degraded channel matters more, as it did for task identification on UNIVERSE. A prospective recording in which contact is deliberately loosened would test the scheme on degradation as it occurs.

# 7. Conclusions

The contact indicator of a consumer EEG headset tracked raw-signal quality at every electrode on three public corpora, and on two of them intermediate contact already raised band powers 1.2- to 5.4-fold. Trained with real recordings that the devices flagged as poor, CAFT predicted upcoming self-reported fatigue events in held-out CogBeacon participants with a ROC-AUC of 0.731 on clean recordings, above the best published value for this design and level with a refitted task-feature forest (0.726), and kept 0.717 on a fixed bank of real poor-quality rounds against 0.696 with standard training (+0.020; 95% CI 0.008 to 0.035). The gain replicated with a second facial indicator, on a second seed set, in five further degradation families and on a second corpus, and gated fusion exceeded concatenation fusion trained the same way. On that corpus, where the EEG carries the signal, training on real poor-contact recordings exceeded electrode dropout and random windows. The robustness came from exposure to degraded channels during training and from the learned weighting of channels, so the device indicator serves to validate the measurement and to supply real degraded recordings for training, and in the sensitivity analyses the trained model tolerated erroneous indicators, changing by at most 0.014 in ROC-AUC. On the full recording stream CAFT ranked pre-report windows with a ROC-AUC of 0.725 and gave calibrated probabilities, a proof of concept for continuous fatigue monitoring on consumer sensors.
